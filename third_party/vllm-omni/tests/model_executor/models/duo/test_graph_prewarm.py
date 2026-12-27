# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.duo.pipeline import DuoPipeline

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_prewarm_remembers_resident_personas_and_retries_evicted_graphs():
    def missing_pool():
        raise RuntimeError("needs prewarm")

    pipeline = SimpleNamespace(
        graphs={"a": object(), "b": object()},
        _text_graph_prewarm_signatures={},
        options={"joint_execution": False, "fused_denoise": True, "max_graphs": 32},
        _pool=missing_pool,
    )
    state = SimpleNamespace(extra={"realization_sampling_stage": "dmd", "realization_flow_shift": 5.0})
    raw = SimpleNamespace(video=SimpleNamespace(shape=(1, 20, 96)), audio=SimpleNamespace(shape=(1, 58, 32)))
    for rows, key in [(3, "a"), (5, "b")]:
        signature = ((1, 20, 96), (1, 58, 32), (("shared", rows),), "dmd", 5.0, (1, 4))
        pipeline._text_graph_prewarm_signatures[signature] = {key}
    for rows in [3, 5, 3]:
        raw.refiner_groups = [SimpleNamespace(kind="shared", start=0, end=rows)]
        DuoPipeline._prewarm_text_graphs(pipeline, state, raw, [1, 4])
    del pipeline.graphs["a"]
    with pytest.raises(RuntimeError, match="needs prewarm"):
        DuoPipeline._prewarm_text_graphs(pipeline, state, raw, [1, 4])


def test_shared_buckets_keep_real_keys_and_body_selection():
    from vllm_omni.diffusion.models.duo.assembly import assemble_condition, bucket_shared_sequence, bucket_text_sequence
    from vllm_omni.diffusion.models.duo.condition import RealizationConditionTicket
    from vllm_omni.diffusion.models.duo.transformer import refiner_mask

    keys = {}
    for rows in (8, 9, 16, 17, 32, 33, 64, 65, 128, 129):
        cap = next((n for n in (16, 32, 64, 128) if rows <= n), rows)
        values = torch.arange(rows + 3).float()[:, None].expand(-1, 5120)
        c = assemble_condition(
            RealizationConditionTicket("a", 0, 0),
            reference=torch.zeros(24, 1, 4, 4),
            shared=values[:rows],
            shared_lengths=(rows - 1, 1),
            body=values[rows:],
            seed=42,
        )
        raw = c.sequence
        seq = bucket_text_sequence(bucket_shared_sequence(raw, (16, 32, 64, 128)), (4,)).validate()
        assert c.prefix.refiner_text.shape[1] == rows
        assert seq.refiner_text.shape[1] == cap + 4
        assert torch.equal(seq.refiner_text[0, seq.text_selection[:3]], values[rows:])
        mask = refiner_mask(seq)
        visible = torch.cat((torch.arange(rows), torch.arange(cap, cap + 3)))
        assert torch.equal(mask[visible][:, visible], refiner_mask(raw))
        assert not mask[:, rows:cap].any() and not mask[:, -1].any()
        for commit in (False, True):
            key = DuoPipeline._graph_key(None, seq.as_clean() if commit else seq, commit)
            assert keys.setdefault((cap, commit), key) == key
