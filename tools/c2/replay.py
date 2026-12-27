"""Run the actual vLLM Intent decoder on the recorded HF history, via torchrun."""

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from vllm import EngineArgs, ModelRegistry
from vllm.config import set_current_vllm_config
from vllm.config.attention import AttentionConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.model_loader import get_model
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadataBuilder
from vllm.v1.attention.backends.utils import (
    get_supported_kv_cache_layouts,
    resolve_kv_cache_layout,
)
from vllm.v1.core.kv_cache_planning import (
    get_global_kv_cache_groups,
    get_kv_cache_config_from_groups,
)
from vllm.v1.worker.gpu_worker import init_worker_distributed_environment
from vllm.v1.worker.utils import allocate_kv_cache, customize_attention_spec

from vllm_omni.model_executor.models.duo.intent import DuoIntentForConditionalGeneration

RANK = int(os.environ["LOCAL_RANK"])
TP = int(os.environ["WORLD_SIZE"])
DEVICE = torch.device("cuda", RANK)
BATCH = 128
LIMIT = 16384


def report(*args):
    if RANK == 0:
        print(*args, flush=True)


def compare(name, actual, expected):
    a, b = actual.float().flatten(), expected.to(DEVICE).float().flatten()
    cosine = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    report(
        name,
        "cosine",
        cosine,
        "MAE",
        (a - b).abs().mean().item(),
        "max",
        (a - b).abs().max().item(),
    )
    if actual.ndim > 1:
        rows = torch.nn.functional.cosine_similarity(
            a.view(len(actual), -1), b.view(len(actual), -1), dim=1
        )
        report(name, "row median", rows.median().item(), "last", rows[-1].item())
    return cosine


class Replay:
    def __init__(self, config, model, data):
        self.config, self.model, self.data = config, model, data
        layers = [layer.self_attn.attn for layer in model.language_model.model.layers]
        self.specs = {
            layer.layer_name: customize_attention_spec(
                layer.get_attn_backend(), layer.get_kv_cache_spec(config)
            )
            for layer in layers
        }
        widths = [s.head_size for s in self.specs.values()]
        assert (
            widths == [128] * 56 + ([144] if model.c2_mask is not None else [128]) * 8
        )
        layouts = get_supported_kv_cache_layouts(
            {layer.get_attn_backend() for layer in layers}
        )
        layout = resolve_kv_cache_layout(
            config, [[x.name for x in layouts]], self.specs.values()
        )
        groups = get_global_kv_cache_groups(config, [self.specs])
        assert len(groups) == 1
        cache = get_kv_cache_config_from_groups(config, groups, 5 * 1024**3 // TP)
        views = allocate_kv_cache(cache, DEVICE, layout)
        by_width = defaultdict(list)
        for layer in layers:
            layer.kv_cache = views[layer.layer_name]
            by_width[layer.head_size].append(layer.layer_name)
        self.builders = [
            (
                names,
                FlashAttentionMetadataBuilder(
                    self.specs[names[0]], names, config, DEVICE
                ),
            )
            for names in by_width.values()
        ]
        self.block = layers[0].kv_cache.size(2)
        assert cache.num_blocks * self.block >= LIMIT
        report(
            "KV",
            layout,
            cache.num_blocks,
            layers[0].kv_cache.shape,
            layers[-1].kv_cache.shape,
        )
        self.table = torch.arange(
            cache.num_blocks, dtype=torch.int32, device=DEVICE
        ).flip(0)[None]
        self.starts = torch.zeros(2, dtype=torch.int32, device=DEVICE)
        self.seq = torch.zeros(1, dtype=torch.int32, device=DEVICE)
        self.slot = torch.zeros(BATCH, dtype=torch.long, device=DEVICE)
        self.pos = torch.zeros((3, BATCH), dtype=torch.long, device=DEVICE)
        self.emb = torch.empty(
            (BATCH, config.model_config.hf_text_config.hidden_size),
            dtype=torch.bfloat16,
            device=DEVICE,
        )
        self.graphs = {}
        self.pad = False
        self.offset = 0

    def slots(self, start, end):
        rows = torch.arange(start, end, device=DEVICE)
        return self.table[0, rows // self.block].long() * self.block + rows % self.block

    def forward(self, ids, pos, video, graph, action):
        n = len(ids)
        # Two graph buckets. Flush padding and preserve the actual query length.
        padded = BATCH if self.pad and n > 1 else n
        end = self.offset + n
        assert end <= LIMIT
        self.slot[n:].fill_(-1)
        self.pos[:, n:].zero_()
        self.emb[n:].zero_()
        self.pos[:, :n].copy_(pos)
        self.seq.fill_(end)
        self.slot[:n].copy_(self.slots(self.offset, end))
        emb = self.model.embed_input_ids(
            ids, video, is_multimodal=ids == self.data["vid"]
        )
        self.emb[:n].copy_(emb)
        self.model.prepare_runner_inputs(
            input_ids=None,
            positions=self.pos[:, :n],
            inputs_embeds=emb,
            req_ids=["hlm"],
            num_computed_tokens=np.array([self.offset]),
            num_scheduled_tokens=np.array([n]),
            input_ids_buffer=ids,
            sampling_extra_args=[
                {"intent_first_user": self.data["prefix"], "realization_action": action}
            ],
        )
        starts = torch.tensor([0, n], dtype=torch.int32)
        self.starts.copy_(starts)
        common = CommonAttentionMetadata(
            query_start_loc=self.starts,
            query_start_loc_cpu=starts,
            seq_lens=self.seq,
            num_reqs=1,
            num_actual_tokens=padded,
            max_query_len=padded,
            max_seq_len=LIMIT,
            block_table_tensor=self.table,
            slot_mapping=self.slot[:padded],
        )
        metadata = {}
        for names, builder in self.builders:
            meta = builder.build(0, common)
            metadata.update(dict.fromkeys(names, meta))
        with set_forward_context(
            metadata,
            self.config,
            num_tokens=padded,
            slot_mapping=dict.fromkeys(metadata, self.slot[:padded]),
        ):

            def run():
                return self.model(
                    None, self.pos[:, :padded], inputs_embeds=self.emb[:padded]
                )

            if graph:
                if padded not in self.graphs:
                    capture = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(capture, stream=torch.cuda.current_stream()):
                        out = run()
                    self.graphs[padded] = capture, out, common, metadata
                capture, out, _, _ = self.graphs[padded]
                capture.replay()
            else:
                out = run()
        self.offset = end
        return out

    def step(self, step, graph, action=None):
        pixels = step["video"]
        embeddings = None
        if pixels:
            embeddings = self.model._process_video_input(
                dict(
                    type="pixel_values_videos",
                    pixel_values_videos=pixels["pixel_values_videos"].to(DEVICE),
                    video_grid_thw=pixels["video_grid_thw"],
                )
            )[0]
        count = 0
        hidden = []
        for start in range(0, len(step["ids"]), BATCH):
            part = slice(start, start + BATCH)
            ids = step["ids"][part]
            size = int((ids == self.data["vid"]).sum())
            video = [embeddings[count : count + size]] if size else None
            count += size
            out = self.forward(
                ids.to(DEVICE), step["positions"][:, part], video, graph, action
            )
            if "h50" in step:
                hidden.append(
                    out.multimodal_outputs["hidden_states"]["layers"][50][
                        : len(ids)
                    ].clone()
                )
        logits = self.model.compute_logits(
            out.text_hidden_states[len(ids) - 1 : len(ids)]
        )
        return logits[0], torch.cat(hidden) if hidden else None

    def check_mixed_requests(self):
        """Compare two interleaved paged sequences with separate dense causal attention."""
        first = self.model.language_model.model.layers[56].self_attn
        name = first.attn.layer_name
        builder = next(builder for names, builder in self.builders if name in names)
        table = self.table[0, :6].reshape(2, 3)
        histories = [[], []]
        lengths = [0, 0]
        prefixes = [{"intent_first_user": 8}, {"intent_first_user": 18}]
        for sizes in ([12, 17], [7, 4], [1, 1]):
            n = sum(sizes)
            offsets = torch.tensor([0, sizes[0], n], dtype=torch.int32)
            self.model.c2_mask.prepare(lengths, sizes, prefixes)
            slot = []
            for i, size in enumerate(sizes):
                row = torch.arange(lengths[i], lengths[i] + size, device=DEVICE)
                slot.append(
                    table[i, row // self.block].long() * self.block + row % self.block
                )
                lengths[i] += size
            slots = torch.cat(slot)
            common = CommonAttentionMetadata(
                query_start_loc=offsets.to(DEVICE),
                query_start_loc_cpu=offsets,
                seq_lens=torch.tensor(lengths, device=DEVICE, dtype=torch.int32),
                num_reqs=2,
                num_actual_tokens=n,
                max_query_len=max(sizes),
                max_seq_len=max(lengths),
                block_table_tensor=table,
                slot_mapping=slots,
            )
            meta = builder.build(0, common)
            q, k, v = [
                torch.randn(n, h // TP, 128, dtype=torch.bfloat16, device=DEVICE)
                for h in (64, 8, 8)
            ]
            dq, dk = first.branch(q, k, self.model.c2_mask.enabled[:n])
            q, k, v = (
                torch.cat((q, dq), -1),
                torch.cat((k, dk), -1),
                torch.nn.functional.pad(v, (0, 16)),
            )
            with set_forward_context(
                {name: meta}, self.config, num_tokens=n, slot_mapping={name: slots}
            ):
                out = first.attn(q.flatten(1), k.flatten(1), v.flatten(1)).view_as(q)
            for i, (qi, ki, vi, actual) in enumerate(
                zip(*(x.split(sizes) for x in (q, k, v, out)))
            ):
                histories[i].append((ki, vi))
                keys, values = [
                    torch.cat(xs).float().repeat_interleave(8, 1).transpose(0, 1)
                    for xs in zip(*histories[i])
                ]
                logits = qi.float().transpose(0, 1) @ keys.transpose(1, 2) * (128**-0.5)
                causal = torch.ones(
                    sizes[i], lengths[i], device=DEVICE, dtype=torch.bool
                ).triu(lengths[i] - sizes[i] + 1)
                expected = (
                    logits.masked_fill(causal, -torch.inf).softmax(-1) @ values
                ).transpose(0, 1)
                torch.testing.assert_close(
                    actual.float(), expected, atol=0.025, rtol=0.02
                )
        report("PASS mixed requests across page and prefix boundaries")

    def generate(self, bundle):
        """Feed the model's own decisions back into the next video block."""
        from collections import deque

        from transformers import AutoTokenizer

        from vllm_omni.model_executor.models.duo.duplex.blank_wait import BlankWaitGuard
        from vllm_omni.model_executor.models.duo.token_mask import (
            assistant_bigram_pairs,
            question_speak_bias,
        )

        tokenizer = AutoTokenizer.from_pretrained(
            bundle / "step_000016", local_files_only=True
        )
        wait, speak, eos = tokenizer.convert_tokens_to_ids(
            ["<wait>", "<speak>", "<|im_end|>"]
        )
        punct = {
            tokenizer.encode(x, add_special_tokens=False)[0] for x in "。，？！、.,?!\n"
        }
        special = set(tokenizer.all_special_ids) | {wait, speak, eos}
        guard = BlankWaitGuard(4)
        recent = deque(maxlen=24)
        self.offset = pos = 0
        outputs = []
        self.model._duplex_forbidden_ids = self.data["forbidden"]
        self.model._duplex_mask_indices = torch.tensor(
            self.data["forbidden"], device=DEVICE
        )
        self.model._duplex_mask_vocab = self.data["vocab"]
        prompts = [s for s in self.data["steps"] if s["video"]]
        for row, prompt in zip(self.data["rows"], prompts, strict=True):
            user = row["user_ids"]
            force = guard.begin_block(has_text=bool(user)) or row["prefilled_wait"]
            length = len(prompt["ids"]) - int(row["forced_wait"])
            ids = prompt["ids"][:length]
            positions = prompt["positions"][:, :length]
            positions = positions - positions[0, 0] + pos
            pos = int(positions[:, -1].max()) + 1
            action = dict(
                start=self.offset + length,
                limit=128,
                wait=wait,
                speak=speak,
                eos=eos,
                speak_bias=question_speak_bias(row["text"], 0.5),
            )
            pairs = assistant_bigram_pairs(recent, punct, set(user))
            eligible = sorted(
                {t for _, block in recent for t in block} - punct - set(user)
            )
            if pairs:
                action["output_repeat"] = (2.0, pairs)
            if eligible:
                action["spoken_repetition"] = (1.1, eligible)
            if force:
                ids = torch.cat((ids, torch.tensor([wait])))
                positions = torch.cat((positions, torch.full((3, 1), pos)), 1)
                pos += 1
            logits, _ = self.step(
                dict(ids=ids, positions=positions, video=prompt["video"]),
                True,
                None if force else action,
            )
            tokens = [wait] if force else []
            while not force:
                token = int(logits.argmax())
                if token == eos:
                    break
                tokens.append(token)
                logits, _ = self.step(
                    dict(
                        ids=torch.tensor([token]),
                        positions=torch.full((3, 1), pos),
                        video={},
                    ),
                    True,
                    action,
                )
                pos += 1
            content = tuple(t for t in tokens if t not in special)
            text = tokenizer.decode(list(content))
            if tokens[0] == speak and any(t not in punct for t in content):
                recent.append((row["block"], content))
            if not force:
                guard.record(waited=tokens[0] == wait, text=text)
            outputs.append(tokens)
        archive = json.loads((bundle / "hlm_expected.json").read_text())["clock_off"]
        local = [r["generated_token_ids"] for r in self.data["rows"]]
        for name, actual, expected in [
            ("local HF vs archive", local, archive),
            ("vLLM vs archive", outputs, archive),
            ("vLLM vs local HF", outputs, local),
        ]:
            pairs = list(zip(actual, expected, strict=True))
            diff = [i for i, (a, b) in enumerate(pairs, 1) if a != b]
            actions = sum(a[0] == b[0] for a, b in pairs)
            report(
                name,
                "actions",
                actions,
                "exact",
                len(pairs) - len(diff),
                "of",
                len(pairs),
                "first difference",
                diff[:1],
            )
            if diff:
                j = diff[0] - 1
                report("first differing IDs", actual[j], "reference", expected[j])
        report("closed loop IDs", outputs)

    def replay(self, graph):
        self.offset = 0
        start = time.monotonic()
        scores = []
        injected = []
        first = self.model.language_model.model.layers[56].self_attn
        if not graph:

            def record(module, inputs, output):
                q, k, enabled = inputs
                injected.append((q.clone(), k.clone(), enabled.clone(), *output))

            hook = first.branch.register_forward_hook(record)
        for i, step in enumerate(self.data["steps"]):
            logits, hidden = self.step(step, graph)
            if not i:
                compare("H50", hidden, step["h50"])
                vis = step["ids"] == self.data["vid"]
                compare("H50 video", hidden[vis], step["h50"][vis])
                compare("H50 non-video", hidden[~vis], step["h50"][~vis])
                if not graph:
                    hook.remove()
                    q, k, enabled, dq, dk = [
                        torch.cat(parts)[: self.offset] for parts in zip(*injected)
                    ]
                    state = torch.load(
                        self.config.model_config.hf_config.intent_c2_clock_off,
                        map_location="cpu",
                        weights_only=True,
                    )["clock"]
                    gate = state["0.gate"].chunk(TP)[RANK].to(DEVICE)
                    for key, base, weight, value in (
                        ("dq", q, "0.q.weight", dq),
                        ("dk", k, "0.k.weight", dk),
                    ):
                        expected = torch.nn.functional.linear(
                            base, state[weight].to(base)
                        ).float()
                        if key == "dq":
                            expected = expected * gate[None, :, None] * (8**0.5)
                        expected[~enabled] = 0
                        torch.testing.assert_close(
                            value, expected.to(value.dtype), rtol=0, atol=0
                        )
                        compare(key, value, step[key].chunk(TP, 1)[RANK])
                slots = self.slots(0, self.offset)
                kv = first.attn.kv_cache[slots // self.block, :, slots % self.block]
                compare("KV56", kv, step["kv"].chunk(TP, 1)[RANK])
                if not graph:
                    torch.testing.assert_close(kv[:, :, 128:144], dk, rtol=0, atol=0)
                assert not kv[: self.data["prefix"], :, 128:144].count_nonzero()
                assert kv[self.data["prefix"] :, :, 128:144].count_nonzero()
                assert not kv[:, :, 272:].count_nonzero()
            scores.append(logits.clone())
        scores = torch.stack(scores)
        reference = torch.stack([s["logits"] for s in self.data["steps"]])
        similarity = compare("logits", scores, reference)
        diffs = (
            (scores.argmax(1).cpu() != reference.argmax(1)).nonzero().flatten().tolist()
        )
        report(
            "TP",
            TP,
            "graph sizes",
            list(self.graphs),
            "steps",
            len(scores),
            "top1 differences",
            diffs,
            "seconds",
            round(time.monotonic() - start, 2),
            "peak GiB",
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
        )
        if diffs:
            first_diff = diffs[0]
            block = sum(bool(s["video"]) for s in self.data["steps"][: first_diff + 1])
            report(
                "first raw difference at block", block, "zero-based step", first_diff
            )
            for name, values in (("HF", reference), ("vLLM", scores)):
                top = values[first_diff].float().topk(4)
                report(
                    name,
                    "candidates",
                    top.indices.tolist(),
                    "scores",
                    top.values.tolist(),
                )
        assert torch.isfinite(scores).all() and similarity > 0.98
        return scores


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("bundle", type=Path)
    parser.add_argument("record", type=Path)
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument(
        "--save-native-h50", type=Path, help="Run the original Step16 first block only"
    )
    baseline.add_argument(
        "--check-native-h50", type=Path, help="Compare the C2 first block with Step16"
    )
    args = parser.parse_args()
    torch.cuda.set_device(DEVICE)
    torch.cuda.set_stream(torch.cuda.Stream())
    data = torch.load(args.record, weights_only=True, map_location="cpu")
    name = DuoIntentForConditionalGeneration.__name__
    ModelRegistry.register_model(name, DuoIntentForConditionalGeneration)
    adapter = str(args.bundle / "step_000016")
    config = EngineArgs(
        model=args.base,
        tokenizer=adapter,
        tensor_parallel_size=TP,
        dtype="bfloat16",
        enable_prefix_caching=False,
        max_model_len=LIMIT,
        max_num_seqs=2,
        max_num_batched_tokens=BATCH,
        limit_mm_per_prompt={"image": 0, "video": 1},
        # The HF recorder stores normalized patches, not raw uint8 pixels.
        mm_device_do_normalize=False,
        block_size=16,
        disable_custom_all_reduce=True,
        attention_config=AttentionConfig(
            backend="FLASH_ATTN",
            flash_attn_version=3 if torch.cuda.get_device_capability()[0] == 9 else 2,
        ),
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL",
            "cudagraph_capture_sizes": [1, BATCH],
        },
        hf_overrides={
            "architectures": [name],
            "text_config": {"vocab_size": data["vocab"]},
            "intent_adapter_path": adapter,
            "duo_intent_tp": True,
            "duo_wide_rows": True,
            **(
                {}
                if args.save_native_h50
                else {"intent_c2_clock_off": str(args.bundle / "adapters-96.pt")}
            ),
        },
    ).create_engine_config()
    with set_current_vllm_config(config):
        init_worker_distributed_environment(config, RANK, local_rank=RANK)
        config.kernel_config.ir_op_priority.set_default()
        model = get_model(vllm_config=config)
        assert model.visual.input_norm.input_dtype is None
        test = Replay(config, model, data)
        if args.save_native_h50:
            assert model.c2_mask is None
            _, hidden = test.step(data["steps"][0], False)
            if RANK == 0:
                with args.save_native_h50.open("xb") as stream:
                    torch.save(hidden.cpu(), stream)
            compare("native H50 vs HF", hidden, data["steps"][0]["h50"])
            torch.distributed.destroy_process_group()
            return
        if args.check_native_h50:
            _, hidden = test.step(data["steps"][0], False)
            reference = torch.load(
                args.check_native_h50, weights_only=True, map_location="cpu"
            )
            torch.testing.assert_close(hidden.cpu(), reference, atol=0, rtol=0)
            report("H50 matches native Step16 exactly")
        test.check_mixed_requests()
        test.pad = True
        eager = test.replay(False)
        graph = test.replay(True)
        compare("graph vs eager", graph, eager)
        torch.testing.assert_close(graph, eager, atol=0, rtol=0)
        test.generate(args.bundle)
        report(
            "PASS: C2 projection, cache and graph assertions. HF agreement reported separately."
        )
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
