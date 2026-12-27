"""CPU-only isolation of the Duo graph key, LRU, stable binding and KV transaction.
No GPU model. H50 values, the initial resident set and per-layer payloads are synthetic.
Run as a standalone process with a trace.jsonl argument from the incident.
"""

import argparse
import collections
import hashlib
import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

F = (
    Path(__file__).resolve().parents[2]
    / "third_party/vllm-omni/vllm_omni/diffusion/models/duo"
)
torch.set_num_threads(1)
pkg = types.ModuleType("duo")
pkg.__path__ = [str(F)]
sys.modules["duo"] = pkg


class Pages:
    """FIFO fallback for machines without vLLM. Slot 0 is the null block."""

    def __init__(self, n, **kwargs):
        self.blocks = [types.SimpleNamespace(block_id=i, ref_cnt=0) for i in range(n)]
        self.free = collections.deque(self.blocks[1:])

    def get_num_free_blocks(self):
        return len(self.free)

    def get_new_blocks(self, n):
        blocks = tuple(self.free.popleft() for _ in range(n))
        for b in blocks:
            assert b.ref_cnt == 0
            b.ref_cnt += 1
        return blocks

    def free_blocks(self, blocks):
        for b in blocks:
            assert b.ref_cnt == 1
            b.ref_cnt -= 1
            self.free.append(b)


try:
    from vllm.v1.core.block_pool import BlockPool
except ImportError:
    BlockPool = Pages
    sys.modules["vllm.v1.core.block_pool"] = types.SimpleNamespace(BlockPool=Pages)
from duo.paged_cache import RealizationPagedCachePool, RealizationGraphWriteBinding  # noqa: E402
from duo.contracts import compact_trailing_padding, RealizationSequence  # noqa: E402
from duo.condition import RealizationConditionTicket  # noqa: E402


def extract(name, begin, end):
    text = (F / f"{name}.py").read_text()
    a = text.index(begin)
    return text[a : text.index(end, a)]


def load_methods():
    # Use production functions verbatim without importing the GPU serving stack.
    source = "from __future__ import annotations\nfrom dataclasses import dataclass, field, replace\n"
    source += extract("pipeline", "@dataclass(frozen=True)", "class DuoPipeline")
    source += extract(
        "pipeline", "def validate_condition(", "def get_duo_pre_process_func"
    )
    source += "class Pipeline:\n"
    for begin, end in [
        ("def _graph_key", "def _prewarm_text_graphs"),
        ("def close_session", "def _commit_eager"),
        ("def release_request", "def release_captured_graphs"),
        ("def _evict(", "def _pool("),
    ]:
        source += extract("pipeline", "    " + begin, "    " + end)
    source += "    def _pool(self): return self.pool\n"
    source += extract("graph", "def clone_sequence", "@contextmanager")
    source += "class Slot:\n" + extract(
        "graph", "    def _copy(", "    @torch.no_grad()\n    def run_chain"
    )
    mod = types.ModuleType("duo.pipeline")
    sys.modules[mod.__name__] = mod
    mod.__package__ = "duo"
    mod.__dict__.update(
        torch=torch,
        RealizationSequence=RealizationSequence,
        RealizationGraphWriteBinding=RealizationGraphWriteBinding,
        all_ranks_finite=lambda t, device: bool(t),
    )
    exec(source, mod.__dict__)
    return mod


m = load_methods()
from duo.assembly import (  # noqa: E402
    assemble_condition,
    bucket_shared_sequence,
    bucket_text_sequence,
)


class Slot(m.Slot):
    def __init__(self, model, pool, seq, *, commit, **kwargs):
        self.sequence = m.clone_sequence(seq)
        self.times = torch.ones(1)
        self.dt = torch.zeros(())
        self.commit, self.pool = commit, pool
        self.sampling_stage = "dmd"
        self.plan = types.SimpleNamespace(
            update=lambda *a, **k: None, native_runtime=None
        )
        self.transaction = self.time_conditioning = None
        self.replay_count = 0
        self.graph = types.SimpleNamespace(replay=self.replay)
        self.finite = torch.tensor(True)
        self.output = (self.sequence.video, self.sequence.audio)

    def replay(self):
        binding = self.transaction
        if not self.replay_count:
            self.ptrs = binding.slots.data_ptr(), binding.retain.data_ptr()
        assert self.ptrs == (binding.slots.data_ptr(), binding.retain.data_ptr())
        assert torch.equal(binding.slots, self.pool._pending.slots)
        assert torch.equal(binding.retain, self.pool._pending.retain)
        write(self.pool, binding, self.payload)


m.RealizationGraphSlot = Slot
bounds = (1, 4, 8, 16, 32, 64, 128)


def write(pool, tx, payload):
    for layer in range(2):
        pool.write_layer(tx, layer, payload + layer, -payload - layer)


def inputs(shared, n, k, session, shared_buckets):
    key = int(hashlib.sha256(f"42:explicit:{k}".encode()).hexdigest()[:15], 16)
    rng = torch.Generator().manual_seed(key)

    def rand(*shape):
        return torch.randn(shape, generator=rng)

    condition = assemble_condition(
        RealizationConditionTicket(session, 0, k),
        reference=torch.zeros(24, 1, 48, 36),
        shared=rand(shared, 5120),
        body=rand(n, 5120),
        shared_lengths=(shared, 0),
        seed=key,
        codec_mode="duo_5_17",
        rope="new",
    )
    raw = condition.sequence
    if shared_buckets:
        raw = bucket_shared_sequence(raw, shared_buckets)
    seq = compact_trailing_padding(bucket_text_sequence(raw, bounds))
    return condition.prefix, seq, rand(seq.length, 1, 4)


def check(lim, mode, schedule, shared_buckets):
    p = m.Pipeline()
    p.pool = pool = RealizationPagedCachePool(
        layers=2, heads=1, head_dim=4, num_blocks=2304, device="cpu"
    )
    p.graphs, p.sessions, p.retired_fences, p.transformer = {}, {}, {}, None
    p.options = dict(
        max_graphs=lim, reuse_time_conditioning=True, first_gen_ref_chunks=10
    )
    counts = collections.Counter()

    def use(seq, commit, tag):
        key = p._graph_key(seq, commit) + ("dmd", 5.0, None)
        hit = key in p.graphs
        if not hit and len(p.graphs) == lim:
            counts["evictions"] += 1
        slot = p._get_graph_slot(seq, commit, "dmd", 5.0)
        if tag != "prefill" and not hit:
            counts[tag + "_miss"] += 1
        return slot

    # Known resident count from the recording, older keys are placeholders.
    for shared in range(11, 24):
        _, seq, _ = inputs(shared, 1, 0, "prefill", shared_buckets)
        use(seq, False, "prefill")
        use(seq.as_clean(), True, "prefill")
    results = {}
    for tag, shared in [("A", 9), ("B", 8), ("A2", 9)]:
        session = p.sessions[tag] = m._Session(0, 0, pool.empty(), active=tag)
        digest = hashlib.sha256()
        logical = {}
        first = None
        for k, n in enumerate(schedule[tag]):
            prefix, seq, payload = inputs(shared, n, k, tag, shared_buckets)
            if prefix is not None:
                tx = pool.reserve(session.cache, prefix.groups)
                data = torch.full((prefix.length, 1, 4), float(shared))
                write(pool, tx, data)
                session.cache = pool.publish(tx, acknowledged=True, finite=True)
            elif k % 5 == 0:
                session.cache = p._evict(pool, session.cache, k - 1)
            session.cache = p._evict(pool, session.cache, max(0, k - 20))
            use(seq, False, tag)
            last_b = tag == "B" and k == len(schedule[tag]) - 1
            if last_b and mode == "cancel":
                break
            seq = seq.as_clean()
            tx = pool.reserve(session.cache, seq.groups)
            if last_b and mode == "abort":
                pool.abort(tx)
                break
            assert tx.slots.numel() == tx.slots.unique().numel() == 2218
            assert tx.slots.min() >= 32 and tx.slots.max() < 73728
            slot = use(seq, True, tag)
            if k == 0:
                first = (slot.replay_count, tx.slots[0].item())
            slot.payload = payload
            slot.run(seq, torch.ones(1), cache=session.cache, transaction=tx)
            assert torch.equal(slot.sequence.refiner_text, seq.refiner_text)
            if shared_buckets:
                assert slot.sequence.shared_valid_rows.item() == shared
                assert slot.sequence.text_valid_rows.item() == n
            session.cache = pool.publish(tx, acknowledged=True, finite=True)
            actual = pool.storage.flatten(2, 3).index_select(2, tx.slots)
            x = payload.index_select(0, tx.retain).bfloat16()
            assert torch.equal(actual[0, 0], x) and torch.equal(actual[0, 1], -x)
            logical[k] = actual
            if tag != "B":
                digest.update(actual.view(torch.uint8).numpy().tobytes())
        # Verify retained history and anchors by logical row after all evictions.
        for span in session.cache.spans:
            g = span.group
            if g.kind == "clean":
                offset = 0 if g.end - g.start == 2160 else 2160
                rows = pool.storage[:, :, list(span.block_ids)].flatten(2, 3)[
                    :, :, : g.end - g.start
                ]
                assert torch.equal(
                    rows, logical[g.block][:, :, offset : offset + g.end - g.start]
                )
        p.release_request(tag)
        assert not pool._live and pool._pending is None and not p.sessions
        assert pool.native.get_num_free_blocks() == 2303
        results[tag] = [len(p.graphs), first, digest.hexdigest()[:16]]
    assert results["A"][2] == results["A2"][2]
    print(
        json.dumps(
            dict(
                limit=lim,
                shared_buckets=shared_buckets,
                mode=mode,
                stats=dict(counts),
                results=results,
                pages_free=2303,
            )
        )
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("trace")
    a = args.parse_args()
    schedule = {"A": [], "B": []}
    for line in open(a.trace):
        if "intent_complete" not in line:
            continue
        x = json.loads(line)
        for label, prefix in [("A", "duplex-f2fdd545"), ("B", "duplex-30fb4d4c")]:
            if x["phase"] == "intent_complete" and x["session_id"].startswith(prefix):
                assert len(schedule[label]) == x["block"]
                schedule[label].append(len(x["body_token_ids"]))
    assert [len(schedule[k]) for k in ("A", "B")] == [116, 9]
    schedule["A2"] = schedule["A"]
    template = F.parents[3] / "apps/duo/deploy.template.yaml"
    config = yaml.safe_load(template.read_text())["stages"][2]["model_config"]["duo"]
    print("allocator", BlockPool.__name__)
    with patch.object(torch.accelerator, "synchronize", lambda device: None):
        for cap, shared in [
            (32, None),
            (64, None),
            (config["max_graphs"], config["shared_graph_buckets"]),
        ]:
            for mode in ["cancel", "complete", "abort"]:
                check(cap, mode, schedule, shared)
