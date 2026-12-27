"""Isolated DiT worker replay. No network service, no gateway, no other stages."""

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import time

import torch
import yaml


def seed(k):
    # Explicit realization_seed=42, legacy training prefix.
    return int(hashlib.sha256(f"42:explicit:{k}".encode()).hexdigest()[:15], 16)


def scenarios(args, ref):
    from vllm_omni.diffusion.models.duo.assembly import assemble_condition
    from vllm_omni.diffusion.models.duo.condition import RealizationConditionTicket
    from vllm_omni.diffusion.models.duo.contracts import (
        RealizationGroup,
        RealizationSequence,
    )
    from vllm_omni.diffusion.models.duo.pipeline import RealizationBlockCondition

    def synthetic(sid, rows, lengths):
        g = torch.Generator().manual_seed(rows)
        shared = torch.randn((rows, 5120), generator=g).bfloat16()
        return [
            assemble_condition(
                RealizationConditionTicket(sid, 0, k),
                reference=ref,
                shared=shared,
                body=torch.randn((n, 5120), generator=g).bfloat16(),
                shared_lengths=(rows, 0),
                seed=seed(k),
                codec_mode="duo_5_17",
                rope="new",
            )
            for k, n in enumerate(lengths)
        ]

    def load(case, rows, lengths):
        if args.conditions is None:
            return synthetic(case, rows, lengths)
        root = args.conditions / case
        with torch.serialization.safe_globals(
            [RealizationBlockCondition, RealizationGroup, RealizationSequence]
        ):
            result = [
                torch.load(f, map_location="cpu", weights_only=True)
                for f in sorted(root.glob("condition_*.pt"))[: len(lengths)]
            ]
        assert len(result) == len(lengths) and all(
            c.block == i for i, c in enumerate(result)
        )
        return result

    def session(name, data):
        return name, [
            replace(c, session_id=name, fence=0, seed=seed(i), final=False)
            for i, c in enumerate(data)
        ]

    # Six slots for A, four for B. Reduce the limit to 6 for a short stress test.
    a = load("A", 9, [1, 1, 1, 1, 1, 5, 3, 3])
    b = load("B", 8, [1, 1, 1, 1, 2, 4, 2, 4, 3])
    for i in range(args.fill_pairs):
        yield session(f"fill{i}", synthetic(f"fill{i}", 11 + i, [1]))
    for tag, data in [("A", a), ("AA", a), ("B", b), ("ABA", a)]:
        yield session(tag, data)


def run(args, pipe, ref):
    from vllm_omni.diffusion.worker.utils import StepRequestState
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    rank = int(os.environ["RANK"])
    out = args.out / f"rank{rank}.jsonl"
    baseline = {}
    pool = pipe._pool()
    initial_free = pool.native.get_num_free_blocks()

    def emit(event, **kwargs):
        with out.open("a") as f:
            print(
                json.dumps(
                    dict(time=time.time(), phase=event, case=tag, block=k, **kwargs)
                ),
                file=f,
            )

    def digest(x):
        return hashlib.sha256(
            x.contiguous().view(torch.uint8).cpu().numpy().tobytes()
        ).hexdigest()[:20]

    def compare(stage, x):
        if tag not in ("A", "AA", "ABA"):
            return
        key = (stage, k)
        v = x.detach().cpu().clone()
        if tag == "A":
            baseline[key] = v
        delta = v.float() - baseline[key].float()
        emit(
            stage,
            hash=digest(v),
            max_abs=delta.abs().max().item(),
            rmse=delta.square().mean().sqrt().item(),
        )

    get_slot = pipe._get_graph_slot

    def tracked(seq, commit, sampling_stage, flow_shift):
        key = pipe._graph_key(seq, commit) + (
            sampling_stage,
            flow_shift,
            pipe.options.get("clean_history_chunks") if commit else None,
        )
        hit = key in pipe.graphs
        evict = not hit and len(pipe.graphs) >= args.limit

        def key_id(x):
            return hashlib.sha256(repr(x).encode()).hexdigest()[:12]

        emit(
            "lookup",
            clean=commit,
            key=key_id(key),
            hit=hit,
            resident=len(pipe.graphs),
            evict=key_id(next(iter(pipe.graphs))) if evict else None,
        )
        slot = get_slot(seq, commit, sampling_stage, flow_shift)
        if commit:
            tx = pool._pending
            # Diagnostics on demand only: synchronous GPU reads change race timing.
            if args.audit:
                idx = tx.slots.cpu()
                assert idx.unique().numel() == idx.numel()
                assert (
                    0 <= idx.min()
                    and idx.max() < pool.storage.shape[2] * pool.page_size
                )
                assert tx.retain.min() >= 0 and tx.retain.max() < seq.length
                emit(
                    "binding",
                    slots=digest(idx),
                    old_slot_ptr=slot.transaction.slots.data_ptr()
                    if slot.transaction
                    else None,
                    pool_ptr=pool.storage.data_ptr(),
                    replays=slot.replay_count,
                )
        return slot

    pipe._get_graph_slot = tracked

    for tag, conditions in scenarios(args, ref):
        for k, c in enumerate(conditions):
            emit(
                "begin",
                seed=c.seed,
                shared=c.sequence.refiner_text.shape[1]
                - c.sequence.text_indices.numel(),
            )
            state = StepRequestState(
                f"{tag}-{k}",
                OmniDiffusionSamplingParams(
                    num_inference_steps=4,
                    extra_args={"realization_early_codec_dispatch": True},
                ),
                prepared_layout=c,
            )
            pipe.prepare_encode(state)
            compare("noise", state.latents)
            pipe.step_scheduler(state, pipe.denoise_step(None, states=[state]))
            if tag == "B" and args.cancel and k == len(conditions) - 1:
                # At the worker-side denoise/clean boundary, not a concurrent network abort.
                pipe.release_step_request(state)
                emit("cancel")
                break
            snapshot = pipe.post_step_output(state)
            assert snapshot is not None
            compare("video", snapshot.output["payload"]["video_latent"])
            compare("audio", snapshot.output["payload"]["audio_latent"])
            if args.pause_ms:
                time.sleep(args.pause_ms / 1000.0)
            emit("clean_start")
            pipe.options["use_cuda_graph"] = not args.eager_clean
            pipe.step_scheduler(state, pipe.denoise_step(None, states=[state]))
            pipe.options["use_cuda_graph"] = True
            pipe.post_decode(state)
            emit("clean_ack", free=pool.native.get_num_free_blocks())
            if args.audit and tag in ("A", "AA", "ABA"):
                spans = pipe.sessions[tag].cache.spans
                ids = [
                    b
                    for s in spans
                    if s.group.kind == "clean" and s.group.block == k
                    for b in s.block_ids
                ]
                pieces = []
                for layer in (0, pool.storage.shape[0] - 1):
                    for s in spans:
                        if s.group.kind == "clean" and s.group.block == k:
                            pieces.append(
                                pool.storage[layer, :, list(s.block_ids)].flatten(1, 2)[
                                    :, : s.group.end - s.group.start
                                ]
                            )
                assert ids
                compare("clean_kv", torch.cat(pieces, dim=1))
        pipe.close_session(tag, 0)
        emit(
            "closed",
            free=pool.native.get_num_free_blocks(),
            pending=pool._pending is not None,
            leases=len(pool._live),
        )
        assert not pipe.sessions and not pool._live and pool._pending is None
        assert pool.native.get_num_free_blocks() == initial_free
    pipe.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--logs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--conditions", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--exact-shared", action="store_true")
    p.add_argument("--fill-pairs", type=int, default=13)
    p.add_argument("--pause-ms", type=int, default=160)
    p.add_argument("--cancel", action="store_true")
    p.add_argument("--eager-clean", action="store_true")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import (
        DiffusionParallelConfig,
        OmniDiffusionConfig,
        TransformerConfig,
    )
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_env,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_omni.diffusion.forward_context import set_forward_context
    from vllm_omni.diffusion.models.duo.pipeline import DuoPipeline
    from vllm_omni.diffusion.models.duo.weights import load_original_directory

    stage = yaml.safe_load((args.logs / "deploy.yaml").read_text())["stages"][2]
    model_config = stage["model_config"]
    template = (
        Path(__file__).resolve().parents[2]
        / "third_party/vllm-omni/apps/duo/deploy.template.yaml"
    )
    defaults = yaml.safe_load(template.read_text())["stages"][2]["model_config"]["duo"]
    if args.limit is None:
        args.limit = defaults["max_graphs"]
    model_config["duo"]["max_graphs"] = args.limit
    if args.exact_shared:
        model_config["duo"].pop("shared_graph_buckets", None)
    else:
        model_config["duo"]["shared_graph_buckets"] = defaults["shared_graph_buckets"]
    base = Path(stage["model"]) / "transformer"
    ref = torch.load(
        args.logs.parent.parent / "assets/reference.pt",
        map_location="cpu",
        weights_only=True,
    )
    tp = int(os.environ["WORLD_SIZE"])
    assert tp == 8 and stage["parallel_config"]["tensor_parallel_size"] == tp
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    init_distributed_environment()
    initialize_model_parallel(
        tensor_parallel_size=tp,
        sequence_parallel_size=1,
        use_vllm_tp_group=True,
        disable_custom_all_reduce=True,
    )
    config = OmniDiffusionConfig.from_kwargs(
        model=str(base),
        dtype=torch.bfloat16,
        step_execution=True,
        parallel_config=DiffusionParallelConfig(**stage["parallel_config"]),
        diffusion_attention_backend="TORCH_SDPA",
    )
    config.model_config = model_config
    config.tf_model_config = TransformerConfig.from_dict(
        json.loads((base / "config.json").read_text())
    )
    with (
        set_current_diffusion_config(config),
        set_forward_context(omni_diffusion_config=config),
        torch.inference_mode(),
    ):
        with torch.device(device):
            pipe = DuoPipeline(config)
        load_original_directory(pipe.transformer, base)
        identity, merge = pipe._load_fixed_adapter()
        pipe.weight_identity = hashlib.sha256(
            repr((identity, merge)).encode()
        ).hexdigest()
        run(args, pipe, ref)
    destroy_distributed_env()


if __name__ == "__main__":
    main()
