from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_deploy_template_asr_sampling_defaults():
    deploy = yaml.safe_load((REPO_ROOT / "deploy.template.yaml").read_text())
    stage0 = deploy["stages"][0]
    assert stage0["stage_id"] == 0
    sp = stage0["default_sampling_params"]
    assert sp["temperature"] == 0.0
    assert sp["max_tokens"] == 64
    assert sp["repetition_penalty"] == 1.05


def test_win4_clears_history_on_length_cap_and_keeps_normal_stop():
    from vllm_omni.model_executor.models.duo.duplex.plugin import DuoDuplexPlugin
    from vllm_omni.model_executor.models.duo.duplex.session import DuoAsrWindowState

    plugin = DuoDuplexPlugin.__new__(DuoDuplexPlugin)
    plugin.asr_stage_id = 0
    plugin.options = {"asr_mode": "win4_auto_r0_nosystem"}
    plugin.language_prior = None

    win = DuoAsrWindowState()
    owner = SimpleNamespace(fence=1, asr_window=win, asr_previous_language=None)
    chunk = SimpleNamespace(fence=1, owner=owner)
    plugin.data_plane = SimpleNamespace(states={"req1": chunk, "req2": chunk})

    audio = np.ones(11333, dtype="<f4") * 0.05
    prompt1 = {
        "multi_modal_data": {"audio": (audio, 16000)},
        "additional_information": {
            "realtime_item_id": "item-1",
            "realization_asr_mode": "win4_auto_r0_nosystem",
            "realization_asr_prefix": "",
            "realization_asr_recheck": False,
            "realization_asr_input_samples": audio.size,
        },
    }
    out_normal = SimpleNamespace(
        request_id="req1",
        outputs=[SimpleNamespace(text="language Chinese<asr_text>你好。", finish_reason="stop")],
    )
    assert plugin.user_transcript(stage_id=0, output=out_normal, prompt=prompt1, finished=True) == "你好"
    assert win.lang_prefix == "language Chinese<asr_text>"
    assert len(win.chunks) == 1

    prompt2 = {
        "multi_modal_data": {"audio": (audio, 16000)},
        "additional_information": {
            "realtime_item_id": "item-2",
            "realization_asr_mode": "win4_auto_r0_nosystem",
            "realization_asr_prefix": "language Chinese<asr_text>你好",
            "realization_asr_recheck": False,
            "realization_asr_input_samples": audio.size,
        },
    }
    out_length = SimpleNamespace(
        request_id="req2",
        outputs=[SimpleNamespace(text="就是那个，就是那个", finish_reason="length")],
    )
    assert plugin.user_transcript(stage_id=0, output=out_length, prompt=prompt2, finished=True) == "就是那个，就是那个"
    assert win.lang_prefix == ""
    assert win.chunks == []


class _FakeByteTokenizer:
    """Tokenizer that splits a multi-byte char across two token IDs to test UTF-8 safety."""

    def __init__(self, vocab: dict[str, list[int]], dec: dict[tuple[int, ...], str]):
        self._vocab = vocab
        self._dec = dec

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._vocab:
            return list(self._vocab[text])
        return [ord(c) for c in text]

    def decode(self, ids: list[int]) -> str:
        key = tuple(ids)
        if key in self._dec:
            return self._dec[key]
        return "".join(chr(i) for i in ids)


def test_asr_presets_table_and_utf8_safe_holdback():
    from vllm_omni.model_executor.models.duo.duplex.plugin import (
        _ASR_PRESETS,
        _AsrPresetSpec,
        _split_holdback_tokens,
    )

    legacy_keys = {
        "default",
        "rb1_w4",
        "rb1_w10",
        "rb1_w15",
        "rb1_w20",
        "rb2_w4",
        "rb2_w10",
        "rb2_w15",
        "rb2_w20",
    }
    new_keys = {
        "w10_rb0",
        "rb1_w10_tail160",
        "rb1_w10_tail96",
        "rb1_w10_tail64",
        "rb1_w10_tail32",
        "rb1_w10_tail160_fastopen",
        "rb1_w10_tail_conf",
        "rb2_w10_tail160",
    }
    assert set(_ASR_PRESETS.keys()) == legacy_keys | new_keys
    # Existing 9 presets stay strictly isolated (no tail-silence / fastopen / conf / smart_punct behavior).
    for key in legacy_keys:
        spec = _ASR_PRESETS[key]
        assert spec.tail_silence_ms is None
        assert spec.first_utterance_tail_ms is None
        assert spec.conf_tail_ms is None
        assert spec.conf_margin is None
        assert spec.smart_punct_holdback is False
    assert _ASR_PRESETS["default"] == _AsrPresetSpec(4, 0)
    assert _ASR_PRESETS["rb1_w20"] == _AsrPresetSpec(20, 1)
    assert _ASR_PRESETS["rb2_w15"] == _AsrPresetSpec(15, 2)
    assert _ASR_PRESETS["w10_rb0"] == _AsrPresetSpec(10, 0)
    assert _ASR_PRESETS["rb1_w10_tail160"] == _AsrPresetSpec(10, 1, tail_silence_ms=160, smart_punct_holdback=True)
    assert _ASR_PRESETS["rb1_w10_tail96"] == _AsrPresetSpec(10, 1, tail_silence_ms=96, smart_punct_holdback=True)
    assert _ASR_PRESETS["rb1_w10_tail64"] == _AsrPresetSpec(10, 1, tail_silence_ms=64, smart_punct_holdback=True)
    assert _ASR_PRESETS["rb1_w10_tail32"] == _AsrPresetSpec(10, 1, tail_silence_ms=32, smart_punct_holdback=True)
    assert _ASR_PRESETS["rb1_w10_tail160_fastopen"] == _AsrPresetSpec(
        10, 1, tail_silence_ms=160, first_utterance_tail_ms=256, smart_punct_holdback=True
    )
    assert _ASR_PRESETS["rb1_w10_tail_conf"] == _AsrPresetSpec(
        10, 1, tail_silence_ms=192, conf_tail_ms=96, conf_margin=2.0, smart_punct_holdback=True
    )
    assert _ASR_PRESETS["rb2_w10_tail160"] == _AsrPresetSpec(10, 2, tail_silence_ms=160, smart_punct_holdback=True)

    # Simulate a rare char "龘" split across two byte tokens [900, 901].
    tok = _FakeByteTokenizer(
        vocab={"今天龘好": [1, 2, 900, 901, 3]},
        dec={
            (1,): "今",
            (2,): "天",
            (900,): "\ufffd",
            (900, 901): "龘",
            (3,): "好",
        },
    )
    assert _split_holdback_tokens(tok, "今天龘好", 2) == ("今天", "龘好")
    assert _split_holdback_tokens(tok, "今天龘好", 1) == ("今天龘", "好")


def test_asr_rollback_preset_short_output_window_limit_and_length_guard():
    from vllm_omni.model_executor.models.duo.duplex.plugin import DuoDuplexPlugin
    from vllm_omni.model_executor.models.duo.duplex.session import DuoAsrWindowState

    class _FakePrior:
        def candidate(self, completion):
            return 42 if "Chinese" in completion.text else None

    plugin = DuoDuplexPlugin.__new__(DuoDuplexPlugin)
    plugin.asr_stage_id = 0
    plugin.options = {"asr_mode": "win4_auto_r0_nosystem"}
    plugin.language_prior = _FakePrior()
    plugin.asr_tokenizer = _FakeByteTokenizer({}, {})

    win = DuoAsrWindowState()
    owner = SimpleNamespace(fence=1, asr_window=win, asr_previous_language=None)
    chunk = SimpleNamespace(fence=1, owner=owner)
    plugin.data_plane = SimpleNamespace(states={f"req{i}": chunk for i in range(1, 16)})

    audio = np.ones(11333, dtype="<f4") * 0.05

    def _run(req_id, item_id, text_out, *, prefix="", recheck=False, max_hist=9, rb=2, finish="stop"):
        prompt = {
            "multi_modal_data": {"audio": (audio, 16000)},
            "additional_information": {
                "realtime_item_id": item_id,
                "realization_asr_mode": "win4_auto_r0_nosystem",
                "realization_asr_preset": f"rb{rb}_w{max_hist + 1}",
                "realization_asr_max_history_chunks": max_hist,
                "realization_asr_rollback_tokens": rb,
                "realization_asr_prefix": prefix,
                "realization_asr_recheck": recheck,
                "realization_asr_input_samples": audio.size,
            },
        }
        out = SimpleNamespace(request_id=req_id, outputs=[SimpleNamespace(text=text_out, finish_reason=finish)])
        return plugin.user_transcript(stage_id=0, output=out, prompt=prompt, finished=True)

    # Chunk 1: 4 chars -> commit "今天", hold "天气"
    assert _run("req1", "i1", "language Chinese<asr_text>今天天气") == "今天"
    assert win.pending == "天气"
    assert len(win.chunks) == 1

    # Chunk 2 (recheck): revises "天气" -> "天好很不错", updates language prior
    assert _run("req2", "i2", "language Chinese<asr_text>今天天好很不错", recheck=True) == "天好很"
    assert win.pending == "不错"
    assert owner.asr_previous_language == 42

    # Chunk 3: short output len=1 < k=2 -> commit nothing, keep committed prefix untouched!
    assert _run("req3", "i3", "啊", prefix="language Chinese<asr_text>今天天好很") is None
    assert win.pending == "啊"
    assert "".join(t for _, _, t in win.chunks) == "今天天好很"

    # Chunk 4: stagnation confirmation (same pending repeated on pause) -> commits immediately
    assert _run("req4", "i4", "啊", prefix="language Chinese<asr_text>今天天好很") == "啊"
    assert win.pending == ""

    # Window grows past 4 chunks up to max_hist=9 (10-chunk window)
    for idx in range(5, 13):
        _run(f"req{idx}", f"i{idx}", "我们去玩", prefix="language Chinese<asr_text>今天天好很啊")
    assert len(win.chunks) == 9

    # Length cap clears window cleanly (same guard as default)
    assert _run("req13", "i13", "重复重复", prefix="language Chinese<asr_text>x", finish="length") == "重复重复"
    assert win.chunks == []
    assert win.pending == ""
    assert win.lang_prefix == ""
    assert owner.asr_previous_language == 42


def test_asr_preset_plan_append_and_runtime_config_validation():
    import pybase64

    from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError
    from vllm_omni.model_executor.models.duo.duplex.plugin import DuoDuplexPlugin
    from vllm_omni.model_executor.models.duo.duplex.session import DuoAsrWindowState

    plugin = DuoDuplexPlugin.__new__(DuoDuplexPlugin)
    plugin.asr_stage_id = 0
    plugin.options = {
        "asr_mode": "win4_auto_r0_nosystem",
        "realization_conditioning": "native_ntp",
        "intent_backend": "vllm",
    }
    plugin.language_prior = None
    plugin.data_plane = SimpleNamespace(begin_request=lambda _req: None)
    plugin.model_state_session_key = lambda sid, epoch: f"{sid}/epoch/{epoch}"

    # Validate runtime_config_for_update accepts valid presets and rejects invalid ones.
    cfg_ok = SimpleNamespace(
        extra_body={"realization_asr_preset": "rb2_w20"},
        response_format="pcm16",
        speed=1.0,
        initial_user_text=None,
        max_tokens=128,
    )
    rc = plugin.runtime_config_for_update(cfg_ok, {})
    assert rc["asr_preset"] == "rb2_w20"

    cfg_bad = SimpleNamespace(
        extra_body={"realization_asr_preset": "rb9_w99"},
        response_format="pcm16",
        speed=1.0,
        initial_user_text=None,
        max_tokens=128,
    )
    try:
        plugin.runtime_config_for_update(cfg_bad, {})
        raise AssertionError("Expected DuplexRuntimeConfigError for invalid preset")
    except DuplexRuntimeConfigError:
        pass

    # Verify plan_append passes preset metadata (rb2_w20 -> max_history_chunks=19, rollback=2).
    audio = np.ones(11333, dtype="<f4") * 0.05
    payload = {
        "audio": pybase64.b64encode(audio.tobytes()).decode("ascii"),
        "format": "pcm_f32le",
        "sample_rate_hz": 16000,
        "realtime_item_id": "item-1",
    }
    win = DuoAsrWindowState()
    state = SimpleNamespace(asr_window=win, asr_previous_language=None, asr_previous_audio=None)
    plan = plugin.plan_append(
        request_id="req-plan-1",
        fence=SimpleNamespace(session_id="s1", epoch=1),
        session_config={"realization_session_state": state, "input_items": [("item-1", {})]},
        runtime_config={"asr_preset": "rb2_w20"},
        seq=1,
        turn_seq=1,
        payload=payload,
        final=True,
        sampling_params=SimpleNamespace(),
    )
    info = plan.prompt["additional_information"]
    assert info["realization_asr_preset"] == "rb2_w20"
    assert info["realization_asr_max_history_chunks"] == 19
    assert info["realization_asr_rollback_tokens"] == 2
    assert plan.flushed_transcript is None


def test_silent_chunk_flush_strips_leading_newline_and_exposes_flushed_transcript():
    from vllm_omni.model_executor.models.duo.duplex.plugin import DuoDuplexPlugin
    from vllm_omni.model_executor.models.duo.duplex.session import DuoAsrWindowState

    class _FakeTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [ord(ch) for ch in text]

        def convert_tokens_to_ids(self, token):
            return 999

    captured_user_ids = []

    class _FakeSerializer:
        prefix = [1, 2, 3]
        separator = [3]

        def fragment(self, rgb, *, frame_start, user_token_ids):
            captured_user_ids.append(list(user_token_ids))
            return SimpleNamespace(
                prompt={"prompt_token_ids": [10, 11]},
                expected_token_ids=[10, 11],
            )

    plugin = DuoDuplexPlugin.__new__(DuoDuplexPlugin)
    plugin.options = {
        "asr_mode": "win4_auto_r0_nosystem",
        "realization_conditioning": "native_ntp",
        "intent_backend": "vllm",
        "wait_until_first_utterance_complete": False,
        "intent_output_repeat_penalty": 0.0,
        "intent_spoken_repetition_penalty": 1.0,
    }
    plugin.tokenizer = _FakeTokenizer()
    plugin.eos = 2
    plugin.c2_clock_off = False
    plugin.max_rows = 4096
    plugin.intent_position_limit = 4096
    plugin._repeat_punctuation_ids = set()
    plugin.data_plane = SimpleNamespace(begin_request=lambda _req: None, bind_state=lambda _req, _st: None)
    plugin._frames_per_block = lambda: 17
    plugin._prepare_camera_frames = lambda *_args, **_kwargs: np.zeros((17, 4, 4, 3), dtype=np.uint8)

    def _make_state(pending: str, last_asr_item_id: str | None):
        win = DuoAsrWindowState(
            chunks=[("item-6", np.zeros(11333, dtype="<f4"), "理想L")] if last_asr_item_id else [],
            lang_prefix="language Chinese<asr_text>" if last_asr_item_id else "",
            pending=pending,
            last_asr_item_id=last_asr_item_id,
        )
        return SimpleNamespace(
            fence=1,
            request_id="req-0",
            connector=SimpleNamespace(closed=False),
            busy=False,
            last_frames=None,
            next_block=7,
            consumed_input_items={"item-6"},
            history_cursor=0,
            asr_window=win,
            media_reset_generation=0,
            reset_media_cache=False,
            first_utterance_complete=True,
            first_utterance_seen=True,
            waiting_for_user=False,
            native_intent=False,
            blank_wait=SimpleNamespace(begin_block=lambda *, has_text: False, seen_user=True, waits_after_reply=0),
            prefilled_wait=False,
            serializer=_FakeSerializer(),
            ledger=[],
            expected=[],
            intent_last_position=0,
            recent_assistant_speech=[],
            native_evicted=0,
            fragment=None,
            intent_done=False,
            pending_tail_token=None,
        )

    silent_msg = {"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": "native-duplex:input-audio"}}]}

    # 1. Silent chunk with held-back tail flushes "六" with NO leading "\n" and returns flushed_transcript.
    state = _make_state(pending="六", last_asr_item_id="item-6")
    plan = plugin.plan_append(
        request_id="req-7",
        fence=SimpleNamespace(session_id="s1", epoch=1),
        session_config={"realization_session_state": state, "input_items": [("item-6", {}), ("item-7", silent_msg)]},
        runtime_config={"asr_preset": "rb1_w20"},
        seq=7,
        turn_seq=7,
        payload={"is_speech": False, "realtime_item_id": "item-7", "video_frames": []},
        final=True,
        sampling_params=SimpleNamespace(extra_args={}, max_tokens=128),
    )
    assert plan.flushed_transcript == "六"
    assert captured_user_ids[-1] == [ord("六")]
    assert state.asr_window.pending == ""
    assert state.asr_window.chunks == []

    # 2. Silent chunk without held-back tail returns flushed_transcript=None and empty tokens.
    state_empty = _make_state(pending="", last_asr_item_id=None)
    plan_empty = plugin.plan_append(
        request_id="req-8",
        fence=SimpleNamespace(session_id="s1", epoch=1),
        session_config={"realization_session_state": state_empty, "input_items": [("item-8", silent_msg)]},
        runtime_config={"asr_preset": "default"},
        seq=8,
        turn_seq=8,
        payload={"is_speech": False, "realtime_item_id": "item-8", "video_frames": []},
        final=True,
        sampling_params=SimpleNamespace(extra_args={}, max_tokens=128),
    )
    assert plan_empty.flushed_transcript is None
    assert captured_user_ids[-1] == []


def test_model_channel_emits_flushed_transcript_to_session_and_realtime_events():
    import asyncio

    from vllm_omni.engine.duplex.config import DuplexSessionConfig
    from vllm_omni.engine.duplex.contracts import (
        DuplexAppendPlan,
        DuplexStageRequestContext,
        DuplexStageSubmissionResult,
    )
    from vllm_omni.engine.duplex.realtime_events import (
        InputTranscriptionCompleted,
        RealtimeProjectionState,
        project_internal_event,
    )
    from vllm_omni.engine.duplex.session.engine_session import DuplexEngineSession
    from vllm_omni.engine.duplex.session.model_channel import ModelChannel

    emitted: list[dict[str, object]] = []
    session = DuplexEngineSession(session_id="s-flush", config=DuplexSessionConfig())
    committed = session.commit_audio_input(transcript="")
    session._conversation.item_ids["item-silent-7"] = committed.message
    audio_part = session.input_audio_part("item-silent-7")
    assert audio_part is not None

    channel = ModelChannel.__new__(ModelChannel)
    channel._ctx = SimpleNamespace(session=session)
    channel._out = SimpleNamespace(emit=emitted.append)

    plan = DuplexAppendPlan(prompt={"prompt_token_ids": [1]}, flushed_transcript="六")
    channel._emit_input_transcript(
        plan.flushed_transcript,
        item_id="item-silent-7",
        audio_part=audio_part,
        epoch=session.epoch,
    )

    assert committed.message["transcript"] == "六"
    assert audio_part["transcript"] == "六"
    assert len(emitted) == 1
    assert emitted[0] == {
        "type": "input.transcribed",
        "transcript": "六",
        "epoch": session.epoch,
        "realtime_item_id": "item-silent-7",
    }

    rt_state = RealtimeProjectionState(session_id="s-flush")
    rt_state.conversation_items["item-silent-7"] = {
        "id": "item-silent-7",
        "role": "user",
        "content": [{"type": "input_audio", "transcript": ""}],
    }
    rt_events = project_internal_event(rt_state, emitted[0])
    assert len(rt_events) == 1
    assert isinstance(rt_events[0], InputTranscriptionCompleted)
    assert rt_events[0].item_id == "item-silent-7"
    assert rt_events[0].transcript == "六"
    assert rt_state.conversation_items["item-silent-7"]["content"][0]["transcript"] == "六"

    # Re-emitting on the same item_id is rejected once transcript is populated (no duplicate).
    channel._emit_input_transcript(
        "六",
        item_id="item-silent-7",
        audio_part=audio_part,
        epoch=session.epoch,
    )
    assert len(emitted) == 1

    # Also verify _append_via_data_plane only emits flushed_transcript AFTER submit + commit succeed.
    async def _run_append_via_data_plane_checks():
        s2 = DuplexEngineSession(session_id="s-append", config=DuplexSessionConfig())
        s2.capabilities = SimpleNamespace(supports_core_resumable_request=True)
        out_events: list[dict[str, object]] = []
        fail_submit = True

        async def _submit(sub):
            if fail_submit:
                raise RuntimeError("submit failed")
            return DuplexStageSubmissionResult(
                request_id=sub.context.request_id,
                stage_id=sub.context.stage_id,
                replica_id=0,
            )

        async def _prepare_append_plan(**_kwargs):
            return DuplexAppendPlan(prompt={"prompt_token_ids": [1]}, flushed_transcript="六")

        plugin = SimpleNamespace(
            pipelined_input_limit=0,
            input_stage_id=lambda _payload: 0,
            stage_is_resumable=lambda _sid, _caps: True,
            extra_prompt_config=lambda _rc: {},
            prepare_prompt_config=lambda cfg, **_kw: cfg,
            prepare_append_plan=_prepare_append_plan,
            runtime_patch_for_submitted_prompt=lambda _p: None,
            commit_append_plan=lambda _rid: None,
            data_plane=SimpleNamespace(close_stream=lambda _rid: None),
        )

        def _ensure_stage_request(sess, *, stage_id, fence, final_stage_id=None, **_kw):
            rid = f"req-{sess.turn_id}-{stage_id}"
            sess.reserve_stage_request(stage_id, rid, fence=fence)
            return DuplexStageRequestContext(
                request_id=rid,
                session_id=sess.session_id,
                fence=fence,
                stage_id=stage_id,
                final_stage_id=stage_id if final_stage_id is None else final_stage_id,
                config_generation=0,
                sampling_params=(SimpleNamespace(),),
            )

        manager = SimpleNamespace(
            stage_request_id=lambda fence, *, stage_id, resumable: f"req-{fence.turn_id}-{stage_id}",
            ensure_stage_request=_ensure_stage_request,
            unregister_request=lambda _rid: None,
        )
        ch = ModelChannel.__new__(ModelChannel)
        ch._ctx = SimpleNamespace(
            session=s2,
            plugin=plugin,
            manager=manager,
            stage_port=SimpleNamespace(stage_count=1, submit=_submit, cleanup=lambda *_a, **_kw: asyncio.sleep(0)),
            history_calibration=None,
            run=SimpleNamespace(concurrent_turn_requests_released=False),
            model_state=SimpleNamespace(),
        )
        ch._out = SimpleNamespace(emit=out_events.append)
        ch._input_transcriptions = {}
        ch._pipeline_transcription_waiters = {}

        # Case A: submit fails -> NO flushed transcript emitted, item audio_part untouched.
        c_fail = s2.commit_audio_input(transcript="")
        s2._conversation.item_ids["item-fail-1"] = c_fail.message
        p_fail = s2.input_audio_part("item-fail-1")
        try:
            await ch._append_via_data_plane(
                {"is_speech": False, "realtime_item_id": "item-fail-1"},
                final=True,
                operation_id="op-fail",
                expected_epoch=s2.epoch,
                input_audio_part=p_fail,
            )
            raise AssertionError("Expected RuntimeError on failed submit")
        except RuntimeError as exc:
            assert "submit failed" in str(exc)
        assert "transcript" not in p_fail
        assert not out_events

        # Case B: submit succeeds -> flushed transcript emitted and attached to silent item.
        fail_submit = False
        c_ok = s2.commit_audio_input(transcript="")
        s2._conversation.item_ids["item-ok-7"] = c_ok.message
        p_ok = s2.input_audio_part("item-ok-7")
        res = await ch._append_via_data_plane(
            {"is_speech": False, "realtime_item_id": "item-ok-7"},
            final=True,
            operation_id="op-ok",
            expected_epoch=s2.epoch,
            input_audio_part=p_ok,
        )
        assert res["ok"] is True
        assert p_ok["transcript"] == "六"
        assert c_ok.message["transcript"] == "六"
        assert out_events == [
            {
                "type": "input.transcribed",
                "transcript": "六",
                "epoch": s2.epoch,
                "realtime_item_id": "item-ok-7",
            }
        ]

    asyncio.run(_run_append_via_data_plane_checks())


class _FakeTailVad:
    """Deterministic frame-level VAD stub for testing trailing-silence dynamics."""

    frame_samples = 512
    sample_rate_hz = 16000

    def __init__(self):
        self.probs_queue: list[list[float]] = []
        self.new_state_calls = 0
        self.seen_states: list[int] = []
        self._cur_probs: list[float] = []
        self._frame_idx = 0

    def set_next_chunk_probs(self, probs: list[float]) -> None:
        self.probs_queue.append(list(probs))

    def new_state(self):
        self.new_state_calls += 1
        return 0

    def infer(self, frame, state):
        if self._frame_idx >= len(self._cur_probs):
            self._cur_probs = self.probs_queue.pop(0) if self.probs_queue else [0.9] * 22
            self._frame_idx = 0
        prob = self._cur_probs[self._frame_idx]
        self._frame_idx += 1
        self.seen_states.append(state)
        return prob, state + 1


def test_dynamic_tail_silence_presets_and_guards():
    import pybase64

    from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError
    from vllm_omni.model_executor.models.duo.duplex.plugin import DuoDuplexPlugin
    from vllm_omni.model_executor.models.duo.duplex.session import DuoAsrWindowState

    class _FakePrior:
        def candidate(self, completion):
            return 42 if "Chinese" in completion.text else None

    vad = _FakeTailVad()
    plugin = DuoDuplexPlugin.__new__(DuoDuplexPlugin)
    plugin.asr_stage_id = 0
    plugin.options = {
        "asr_mode": "win4_auto_r0_nosystem",
        "realization_conditioning": "native_ntp",
        "intent_backend": "vllm",
    }
    plugin.language_prior = _FakePrior()
    plugin.asr_tokenizer = _FakeByteTokenizer({}, {})
    plugin.asr_vad = None
    plugin.data_plane = SimpleNamespace(begin_request=lambda _req: None)
    plugin.model_state_session_key = lambda sid, epoch: f"{sid}/epoch/{epoch}"

    # Fail closed when Silero VAD is missing for tail-silence presets, while w10_rb0 / rb1_w10 still pass.
    def _cfg(preset):
        return SimpleNamespace(
            extra_body={"realization_asr_preset": preset},
            response_format="pcm16",
            speed=1.0,
            initial_user_text=None,
            max_tokens=128,
        )

    assert plugin.runtime_config_for_update(_cfg("w10_rb0"), {})["asr_preset"] == "w10_rb0"
    assert plugin.runtime_config_for_update(_cfg("rb1_w10"), {})["asr_preset"] == "rb1_w10"
    try:
        plugin.runtime_config_for_update(_cfg("rb1_w10_tail160"), {})
        raise AssertionError("Expected DuplexRuntimeConfigError without asr_vad")
    except DuplexRuntimeConfigError:
        pass

    plugin.asr_vad = vad
    for preset in (
        "rb1_w10_tail160",
        "rb1_w10_tail96",
        "rb1_w10_tail64",
        "rb1_w10_tail32",
        "rb1_w10_tail160_fastopen",
        "rb1_w10_tail_conf",
        "rb2_w10_tail160",
    ):
        assert plugin.runtime_config_for_update(_cfg(preset), {})["asr_preset"] == preset

    # Verify plan_append sets logprobs=2 ONLY for rb1_w10_tail_conf, not for rb1_w10 or rb1_w10_tail160.
    audio = np.ones(11333, dtype="<f4") * 0.05
    payload = {
        "audio": pybase64.b64encode(audio.tobytes()).decode("ascii"),
        "format": "pcm_f32le",
        "sample_rate_hz": 16000,
        "realtime_item_id": "i-lp",
    }
    for preset, expect_lp in (("rb1_w10", None), ("rb1_w10_tail160", None), ("rb1_w10_tail_conf", 2)):
        sp = SimpleNamespace(logprobs=None)
        w = DuoAsrWindowState()
        w.lang_prefix = "language Chinese<asr_text>"
        w.chunks = [("i-0", audio, "你好"), ("i-1", audio, "今天")]
        st = SimpleNamespace(asr_window=w, asr_previous_language=None, asr_previous_audio=None)
        plugin.plan_append(
            request_id=f"req-{preset}",
            fence=SimpleNamespace(session_id="s1", epoch=1),
            session_config={"realization_session_state": st, "input_items": [("i-1", {}), ("i-lp", {})]},
            runtime_config={"asr_preset": preset},
            seq=1,
            turn_seq=1,
            payload=payload,
            final=True,
            sampling_params=sp,
        )
        assert sp.logprobs == expect_lp

    # Now exercise rb1_w10_tail160 dynamics:
    # - Chunk 1 (fresh start): even with 224ms silence, never releases early.
    # - Chunk 2 (recheck completed): with 224ms silence >= 160ms, releases immediately (fixes 2-chunk utterances)!
    # - Chunk 3 (continuation, 96ms silence < 160ms): holds back 1 token.
    # - Chunk 4 (continuation, 160ms silence >= 160ms): releases full text AND keeps window intact!
    win = DuoAsrWindowState()
    owner = SimpleNamespace(fence=1, asr_window=win, asr_previous_language=None)
    chunk = SimpleNamespace(fence=1, owner=owner)
    plugin.data_plane = SimpleNamespace(states={f"r{i}": chunk for i in range(1, 10)})

    def _step(
        req_id,
        item_id,
        text_out,
        *,
        prefix="",
        recheck=False,
        rb=1,
        tail_ms=160,
        conf_tail_ms=None,
        conf_margin=None,
        finish="stop",
        token_ids=None,
        logprobs=None,
    ):
        timing = {}
        prompt = {
            "multi_modal_data": {"audio": (audio, 16000)},
            "additional_information": {
                "realtime_item_id": item_id,
                "realization_asr_mode": "win4_auto_r0_nosystem",
                "realization_asr_max_history_chunks": 9,
                "realization_asr_rollback_tokens": rb,
                "realization_asr_tail_silence_ms": tail_ms,
                "realization_asr_conf_tail_ms": conf_tail_ms,
                "realization_asr_conf_margin": conf_margin,
                "realization_asr_prefix": prefix,
                "realization_asr_recheck": recheck,
                "realization_asr_input_samples": audio.size,
                "realization_asr_timing": timing,
            },
        }
        comp = SimpleNamespace(text=text_out, finish_reason=finish, token_ids=token_ids, logprobs=logprobs)
        out = SimpleNamespace(request_id=req_id, outputs=[comp])
        return plugin.user_transcript(stage_id=0, output=out, prompt=prompt, finished=True), timing

    # 22 full 512-sample frames in 11333 samples.
    vad.set_next_chunk_probs([0.9] * 15 + [0.1] * 7)  # 224ms trailing silence
    t1, m1 = _step("r1", "c1", "language Chinese<asr_text>你好")
    assert t1 == "你" and win.pending == "好"
    assert m1["trailing_silence_ms"] == 224 and m1["tail_released"] is False
    assert vad.new_state_calls == 1 and win.vad_state == 22

    # Chunk 2 (recheck): recheck completes with valid lang_prefix and 224ms silence >= 160ms -> releases immediately!
    vad.set_next_chunk_probs([0.9] * 15 + [0.1] * 7)
    t2, m2 = _step("r2", "c2", "language Chinese<asr_text>你好吗", recheck=True)
    assert t2 == "好吗" and win.pending == ""
    assert m2["tail_released"] is True
    assert vad.new_state_calls == 1 and win.vad_state == 44  # VAD state carried across chunks

    vad.set_next_chunk_probs([0.9] * 19 + [0.1] * 3)  # 96ms < 160ms -> hold back 1 token
    t3, m3 = _step("r3", "c3", "今天", prefix="language Chinese<asr_text>你好吗")
    assert t3 == "今" and win.pending == "天"
    assert m3["trailing_silence_ms"] == 96 and m3["tail_released"] is False

    vad.set_next_chunk_probs([0.9] * 17 + [0.1] * 5)  # 160ms >= 160ms -> release without clearing window!
    t4, m4 = _step("r4", "c4", "天气真好", prefix="language Chinese<asr_text>你好吗今")
    assert t4 == "天气真好" and win.pending == ""
    assert m4["trailing_silence_ms"] == 160 and m4["tail_released"] is True
    assert len(win.chunks) == 4  # Window preserved for mid-utterance pauses!
    assert win.last_tail_silence_ms == 160 and win.last_tail_item_id == "c4"

    # rb2_w10_tail160: holds back 2 tokens while speaking, releases all on >=160ms silence.
    vad.set_next_chunk_probs([0.9] * 21 + [0.1] * 1)  # 32ms -> hold back 2
    t5, m5 = _step("r5", "c5", "一二三四", prefix="language Chinese<asr_text>你好吗今天气真好", rb=2, tail_ms=160)
    assert t5 == "一二" and win.pending == "三四" and m5["tail_released"] is False

    vad.set_next_chunk_probs([0.9] * 16 + [0.1] * 6)  # 192ms >= 160ms -> release all
    t6, m6 = _step("r6", "c6", "三四五", prefix="language Chinese<asr_text>你好吗今天气真好一二", rb=2, tail_ms=160)
    assert t6 == "三四五" and win.pending == "" and m6["tail_released"] is True

    # rb1_w10_tail_conf: two-stage threshold (192ms direct, 96-191ms needs margin>=2.0 or ?/!, <96ms never).
    def _lp(top1, top2):
        return {100: SimpleNamespace(logprob=top1), 101: SimpleNamespace(logprob=top2)}

    # 64ms (<96ms) with high margin -> STILL holds back!
    vad.set_next_chunk_probs([0.9] * 20 + [0.1] * 2)
    t7, m7 = _step(
        "r7",
        "c7",
        "开心吗",
        prefix="language Chinese<asr_text>x",
        tail_ms=192,
        conf_tail_ms=96,
        conf_margin=2.0,
        token_ids=[ord("开"), ord("心"), ord("吗")],
        logprobs=[_lp(-0.1, -5.0), _lp(-0.1, -5.0), _lp(-0.05, -4.0)],
    )
    assert t7 == "开心" and win.pending == "吗" and m7["tail_released"] is False

    # 128ms (in 96..191ms) with LOW margin and no terminal punct -> holds back.
    vad.set_next_chunk_probs([0.9] * 18 + [0.1] * 4)
    t8, m8 = _step(
        "r8",
        "c8",
        "吗好呀",
        prefix="language Chinese<asr_text>x",
        tail_ms=192,
        conf_tail_ms=96,
        conf_margin=2.0,
        token_ids=[ord("吗"), ord("好"), ord("呀")],
        logprobs=[_lp(-0.1, -5.0), _lp(-0.1, -5.0), _lp(-0.5, -1.2)],
    )
    assert t8 == "吗好" and win.pending == "呀" and m8["tail_released"] is False

    # 128ms (in 96..191ms) with HIGH margin (>= 2.0) -> releases!
    vad.set_next_chunk_probs([0.9] * 18 + [0.1] * 4)
    t9, m9 = _step(
        "r9",
        "c9",
        "呀对了",
        prefix="language Chinese<asr_text>x",
        tail_ms=192,
        conf_tail_ms=96,
        conf_margin=2.0,
        token_ids=[ord("呀"), ord("对"), ord("了")],
        logprobs=[_lp(-0.1, -5.0), _lp(-0.1, -5.0), _lp(-0.05, -2.5)],
    )
    assert t9 == "呀对了" and win.pending == "" and m9["tail_released"] is True and m9["last_token_margin"] >= 2.0

    # Length cap clears window AND resets VAD state.
    win.clear()
    assert win.vad_state is None and win.last_tail_silence_ms is None and win.last_tail_item_id is None


def test_fastopen_releases_first_utterance_gate_only_for_fastopen_preset():
    from vllm_omni.model_executor.models.duo.duplex.plugin import DuoDuplexPlugin
    from vllm_omni.model_executor.models.duo.duplex.session import DuoAsrWindowState

    class _FakeTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [ord(c) for c in text]

        def convert_tokens_to_ids(self, tok):
            return {"<wait>": 151670, "<speak>": 151671}.get(tok, 1)

    class _FakeSerializer:
        prefix = [1, 2, 3, 4]
        separator = [4]

        def fragment(self, rgb, frame_start, user_token_ids):
            return SimpleNamespace(
                prompt={"prompt_token_ids": list(user_token_ids)},
                expected_token_ids=list(user_token_ids),
            )

    def _run_intent(preset: str, tail_ms: int, pending: str):
        plugin = DuoDuplexPlugin.__new__(DuoDuplexPlugin)
        plugin.options = {
            "wait_until_first_utterance_complete": True,
            "intent_question_speak_bias": 0.5,
            "intent_output_repeat_penalty": 0.0,
            "intent_spoken_repetition_penalty": 1.0,
        }
        plugin.max_rows = 32768
        plugin.intent_position_limit = 1048576
        plugin.eos = 151645
        plugin.c2_clock_off = False
        plugin.tokenizer = _FakeTokenizer()
        plugin.data_plane = SimpleNamespace(begin_request=lambda _r: None, bind_state=lambda _r, _s: None)
        plugin._frames_per_block = lambda: 17

        win = DuoAsrWindowState(
            pending=pending,
            last_asr_item_id="item-1",
            last_tail_item_id="item-1",
            last_tail_silence_ms=tail_ms,
        )
        state = SimpleNamespace(
            fence=1,
            request_id="req-1",
            connector=SimpleNamespace(closed=False),
            busy=False,
            last_frames=np.zeros((17, 4, 4, 3), dtype=np.uint8),
            next_block=0,
            consumed_input_items=set(),
            asr_window=win,
            media_reset_generation=0,
            reset_media_cache=False,
            first_utterance_complete=False,
            first_utterance_seen=False,
            waiting_for_user=True,
            native_intent=True,
            blank_wait=SimpleNamespace(begin_block=lambda *, has_text: False, seen_user=False, waits_after_reply=0),
            prefilled_wait=False,
            serializer=_FakeSerializer(),
            intent_last_position=10,
            ledger=[],
            native_turns=[],
            native_rope_shift=0,
            pending_tail_token=None,
            history_cursor=0,
        )
        plugin.plan_append(
            request_id="req-1",
            fence=SimpleNamespace(session_id="s1", epoch=1),
            session_config={
                "realization_session_state": state,
                "input_items": [("item-1", {"role": "user", "content": "你好吗"})],
                "conversation": [],
            },
            runtime_config={"asr_preset": preset},
            seq=1,
            turn_seq=1,
            payload={"is_speech": True, "video_frames": []},
            final=True,
            sampling_params=SimpleNamespace(extra_args={}),
        )
        return state.first_utterance_complete, state.prefilled_wait

    # Standard rb1_w10_tail160 keeps first utterance gate locked on voiced chunk even with 288ms silence.
    assert _run_intent("rb1_w10_tail160", tail_ms=288, pending="") == (False, True)
    # fastopen stays locked if silence < 256ms OR pending tail still exists.
    assert _run_intent("rb1_w10_tail160_fastopen", tail_ms=224, pending="") == (False, True)
    assert _run_intent("rb1_w10_tail160_fastopen", tail_ms=288, pending="吗") == (False, True)
    # fastopen unlocks immediately on the same chunk when silence >= 256ms and no pending tail!
    assert _run_intent("rb1_w10_tail160_fastopen", tail_ms=256, pending="") == (True, False)


def test_smart_punct_holdback_scheme_b_and_legacy_isolation():
    from vllm_omni.model_executor.models.duo.duplex.plugin import DuoDuplexPlugin
    from vllm_omni.model_executor.models.duo.duplex.session import DuoAsrWindowState

    plugin = DuoDuplexPlugin.__new__(DuoDuplexPlugin)
    plugin.asr_stage_id = 0
    plugin.options = {"asr_mode": "win4_auto_r0_nosystem"}
    plugin.language_prior = None
    plugin.asr_tokenizer = _FakeByteTokenizer({}, {})
    vad = _FakeTailVad()
    plugin.asr_vad = vad

    audio = np.ones(11333, dtype="<f4") * 0.05

    def _run_asr(win, text_out, *, rb=1, smart=True, tail_ms=160):
        owner = SimpleNamespace(fence=1, asr_window=win, asr_previous_language=None)
        chunk = SimpleNamespace(fence=1, owner=owner)
        plugin.data_plane = SimpleNamespace(states={"r": chunk})
        if tail_ms is not None:
            vad.set_next_chunk_probs([0.9] * 22)  # 0ms silence -> forces holdback path
        prompt = {
            "multi_modal_data": {"audio": (audio, 16000)},
            "additional_information": {
                "realtime_item_id": "item-x",
                "realization_asr_mode": "win4_auto_r0_nosystem",
                "realization_asr_max_history_chunks": 9,
                "realization_asr_rollback_tokens": rb,
                "realization_asr_tail_silence_ms": tail_ms,
                "realization_asr_smart_punct_holdback": smart,
                "realization_asr_prefix": "language Chinese<asr_text>前面",
                "realization_asr_recheck": False,
                "realization_asr_input_samples": audio.size,
            },
        }
        out = SimpleNamespace(request_id="r", outputs=[SimpleNamespace(text=text_out, finish_reason="stop")])
        return plugin.user_transcript(stage_id=0, output=out, prompt=prompt, finished=True)

    # 1. Scheme B1 during active speech (0ms silence): ALL punctuation (including "？", "！", "，")
    #    stays held back so mid-sentence hallucinated "?" can be removed on the next chunk!
    w1 = DuoAsrWindowState(lang_prefix="language Chinese<asr_text>")
    assert _run_asr(w1, "你那里？", rb=1, smart=True) == "你那里"
    assert w1.pending == "？"

    w2 = DuoAsrWindowState(lang_prefix="language Chinese<asr_text>")
    assert _run_asr(w2, "哎呀！", rb=1, smart=True) == "哎呀"
    assert w2.pending == "！"

    w3 = DuoAsrWindowState(lang_prefix="language Chinese<asr_text>")
    assert _run_asr(w3, "今天，", rb=1, smart=True) == "今天"
    assert w3.pending == "，"

    # 2. smart=True with rb=2: tail containing real word + punct ("样？") stays held back.
    w4 = DuoAsrWindowState(lang_prefix="language Chinese<asr_text>")
    assert _run_asr(w4, "怎样？", rb=2, smart=True) == "怎"
    assert w4.pending == "样？"

    # 3. smart=False (legacy rb1_w10): still holds back "？" untouched.
    w5 = DuoAsrWindowState(lang_prefix="language Chinese<asr_text>")
    assert _run_asr(w5, "怎样？", rb=1, smart=False, tail_ms=None) == "怎样"
    assert w5.pending == "？"

    # 4. Silent-chunk flush (Scheme B1 + question_speak_bias preservation): smart_punct_holdback presets
    #    drop non-question pure punctuation ("，", "！") without flushing to Intent, preserve pure question
    #    marks ("？", "?") so Intent's question_speak_bias still fires on terminal questions, and still flush
    #    real text ("六", "样？"). Legacy rb1_w10 preserves original flush of "，" and "？".
    class _FakeTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [ord(c) for c in text]

        def convert_tokens_to_ids(self, tok):
            return {"<wait>": 151670, "<speak>": 151671}.get(tok, 1)

    class _FakeSerializer:
        prefix = [1, 2, 3, 4]
        separator = [4]

        def fragment(self, rgb, frame_start, user_token_ids):
            return SimpleNamespace(
                prompt={"prompt_token_ids": list(user_token_ids)},
                expected_token_ids=list(user_token_ids),
            )

    def _run_silent_flush(preset: str, pending: str):
        p = DuoDuplexPlugin.__new__(DuoDuplexPlugin)
        p.options = {
            "intent_question_speak_bias": 0.5,
            "intent_output_repeat_penalty": 0.0,
            "intent_spoken_repetition_penalty": 1.0,
        }
        p.max_rows = 32768
        p.intent_position_limit = 1048576
        p.eos = 151645
        p.c2_clock_off = False
        p.tokenizer = _FakeTokenizer()
        p.data_plane = SimpleNamespace(begin_request=lambda _r: None, bind_state=lambda _r, _s: None)
        p._frames_per_block = lambda: 17

        w = DuoAsrWindowState(pending=pending, last_asr_item_id="voiced-1")
        st = SimpleNamespace(
            fence=1,
            request_id="req-f",
            connector=SimpleNamespace(closed=False),
            busy=False,
            last_frames=np.zeros((17, 4, 4, 3), dtype=np.uint8),
            next_block=1,
            consumed_input_items=set(),
            asr_window=w,
            media_reset_generation=0,
            reset_media_cache=False,
            first_utterance_complete=True,
            first_utterance_seen=True,
            waiting_for_user=False,
            native_intent=True,
            blank_wait=SimpleNamespace(begin_block=lambda *, has_text: False, seen_user=True, waits_after_reply=0),
            prefilled_wait=False,
            serializer=_FakeSerializer(),
            intent_last_position=10,
            ledger=[],
            native_turns=[],
            native_rope_shift=0,
            pending_tail_token=None,
            history_cursor=0,
        )
        sp = SimpleNamespace(extra_args={})
        plan = p.plan_append(
            request_id="req-f",
            fence=SimpleNamespace(session_id="s1", epoch=1),
            session_config={"realization_session_state": st, "input_items": [], "conversation": []},
            runtime_config={"asr_preset": preset},
            seq=2,
            turn_seq=2,
            payload={"is_speech": False, "video_frames": []},
            final=True,
            sampling_params=sp,
        )
        speak_bias = sp.extra_args["realization_action"]["speak_bias"]
        return plan.flushed_transcript, plan.prompt["prompt_token_ids"], w.pending, speak_bias

    # New preset drops non-question pure punct on silence -> empty Intent input (clean <blank>) and no broadcast.
    assert _run_silent_flush("rb1_w10_tail160", "，") == (None, [], "", 0.0)
    assert _run_silent_flush("rb1_w10_tail160", "！") == (None, [], "", 0.0)
    # New preset preserves pure ?/？ on silence so Intent's question_speak_bias still fires.
    assert _run_silent_flush("rb1_w10_tail160", "？") == ("？", [ord("？")], "", 0.5)
    assert _run_silent_flush("rb1_w10_tail160", "?") == ("?", [ord("?")], "", 0.5)
    # New preset still flushes real text (including word + punct) on silence.
    assert _run_silent_flush("rb1_w10_tail160", "六") == ("六", [ord("六")], "", 0.0)
    assert _run_silent_flush("rb1_w10_tail160", "样？") == ("样？", [ord("样"), ord("？")], "", 0.5)
    # Legacy rb1_w10 keeps original behavior untouched.
    assert _run_silent_flush("rb1_w10", "，") == ("，", [ord("，")], "", 0.0)
    assert _run_silent_flush("rb1_w10", "？") == ("？", [ord("？")], "", 0.5)
