# SPDX-License-Identifier: Apache-2.0
"""Run from apps/duo with PYTHONPATH=web python -m unittest discover -s tests."""

import base64
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from speaker_gate import RATE, SpeakerGate, enroll


class Detector:
    def run(self, outputs, inputs):
        assert inputs["input"].shape == (1, 576)
        return np.array(float(inputs["input"][0, -1] > 0)), inputs["state"]


def audio(n, value=0.1):
    return np.full(n, value, dtype="<f4")


class GateTest(unittest.TestCase):
    def setUp(self):
        self.a, self.b = np.eye(2)
        self.models = SimpleNamespace(vad=Detector(), vector=Mock(return_value=self.a))

    def test_enrollment_requires_fresh_speech(self):
        for invalid in [
            audio(RATE),
            audio(5 * RATE, 0),
            audio(5 * RATE, np.nan),
            np.concatenate([audio(RATE), audio(4 * RATE, 0)]),
        ]:
            with self.assertRaises(ValueError):
                enroll(self.models, invalid.tobytes())
        self.models.vector.assert_not_called()
        self.assertIs(enroll(self.models, audio(5 * RATE).tobytes()), self.a)

    def test_block_protocol(self):
        gate = SpeakerGate(self.models, self.a)
        for n in (11333, 11334):
            packet = dict(audio=base64.b64encode(audio(n)).decode(), format="pcm_f32le", sample_rate_hz=RATE)
            self.assertTrue(gate.accept(packet))
        for change in [
            dict(audio="!"),
            dict(video_frames=["frame"]),
            dict(sample_rate_hz=8000),
            dict(audio=base64.b64encode(audio(512)).decode()),
        ]:
            with self.assertRaises(ValueError):
                gate.accept({**packet, **change})

    def test_hold_and_handoff(self):
        gate = SpeakerGate(self.models, self.a)
        scores = [0.285, 0.30, 0.285, 0.285, 0.285, 0.285, 0.75, 0.8, 0.45]
        self.models.vector.side_effect = [v * self.a for v in scores]
        self.assertEqual(
            [gate.decide(audio(11333)) for _ in scores], [False, True, True, True, True, False, True, True, False]
        )

    def test_auto_lock_is_per_call(self):
        gate = SpeakerGate(self.models)
        for _ in range(6):
            self.assertTrue(gate.decide(audio(11333)))
            self.assertIsNone(gate.profile)
        self.assertTrue(gate.decide(audio(11334)))
        self.assertIs(gate.profile, self.a)
        self.assertFalse(gate.segments)
        self.models.vector.return_value = self.b
        self.assertFalse(gate.decide(audio(11333)))
        self.assertTrue(SpeakerGate(self.models).decide(audio(11333)))

    def test_auto_budget_only_counts_admitted_speech(self):
        gate = SpeakerGate(self.models)
        for _ in range(15):
            self.assertFalse(gate.decide(audio(11333, 0)))
        self.assertFalse(gate.decide(audio(11333, 0.001)))  # VAD positive, below energy threshold
        self.assertFalse(gate.decide(audio(11333, -0.1)))  # audible, VAD negative
        self.assertEqual(gate.learning_blocks, 0)
        self.assertFalse(gate.expired)
        for _ in range(4):
            self.assertTrue(gate.decide(audio(11333)))
        self.assertIs(gate.profile, self.a)
        self.assertEqual(gate.learning_blocks, 4)
        self.assertFalse(gate.expired)

    def test_competing_speakers_wait_for_majority(self):
        self.models.vector.side_effect = [self.a] * 3 + [self.b] * 6
        gate = SpeakerGate(self.models)
        for _ in range(9):
            gate.decide(audio(11333))
            self.assertIsNone(gate.profile)
        gate.decide(audio(11333))
        self.assertIs(gate.profile, self.b)

    def test_ambiguous_start_expires_to_vad(self):
        gate = SpeakerGate(self.models)
        self.models.vector.side_effect = [self.a, self.b] * 6
        for _ in range(13):
            gate.decide(audio(11333))
        self.assertFalse(gate.decide(audio(11333, 0)))
        self.assertFalse(gate.expired)
        self.assertTrue(gate.decide(audio(11333)))
        self.assertTrue(gate.expired)
        self.assertFalse(gate.segments)
        self.assertFalse(gate.decide(audio(11333, 0)))
        self.assertTrue(gate.decide(audio(11333)))
        self.assertIsNone(gate.profile)
        self.assertEqual(gate.learning_blocks, 14)


if __name__ == "__main__":
    unittest.main()
