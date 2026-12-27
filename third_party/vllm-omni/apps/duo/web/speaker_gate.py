# SPDX-License-Identifier: Apache-2.0
"""Per-call CAM++ microphone gate. Only inference sessions are shared."""

import base64
import json
import os
import subprocess
import sys
import threading

import numpy as np

RATE = 16000
FRAME = 512
MIN_POWER = 0.006**2
OPEN = 0.29
LEARNING_BUDGET = 14


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


class SpeakerModels:
    def __init__(self, cam_path, vad_path):
        import onnxruntime as ort
        import torch

        torch.set_num_threads(1)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.cam, self.vad = (
            ort.InferenceSession(path, options, providers=["CPUExecutionProvider"]) for path in (cam_path, vad_path)
        )
        self.vector(np.zeros(RATE, np.float32))

    def vector(self, pcm):
        import torch
        from torchaudio.compliance.kaldi import fbank

        features = fbank(torch.from_numpy(pcm.copy())[None], num_mel_bins=80, sample_frequency=RATE, dither=0)
        features -= features.mean(0)
        return unit(self.cam.run(None, {"x": features.numpy()[None]})[0].ravel())


class VoiceFrames:
    """Silero 16 kHz streaming state, including partial frames across AV blocks."""

    def __init__(self, vad):
        self.vad = vad
        self.state = np.zeros((2, 1, 128), np.float32)
        self.context = np.zeros(64, np.float32)
        self.pending = np.empty(0, np.float32)

    def speech(self, pcm):
        buf = np.concatenate((self.pending, pcm))
        end = len(buf) // FRAME * FRAME
        self.pending = buf[end:].copy()
        for frame in buf[:end].reshape(-1, FRAME):
            prob, self.state = self.vad.run(
                None,
                {
                    "input": np.concatenate((self.context, frame))[None],
                    "state": self.state,
                    "sr": np.array(RATE, dtype=np.int64),
                },
            )
            self.context = frame[-64:].copy()
            if prob.item() >= 0.5:
                yield frame


def enroll(models, data):
    error = "请重新录制 5 秒，至少包含 2 秒清晰的主讲语音。"
    if len(data) != 5 * RATE * 4:
        raise ValueError(error)
    pcm = np.frombuffer(data, "<f4")
    if not np.isfinite(pcm).all() or np.max(np.abs(pcm)) > 1.05 or np.mean(pcm * pcm) < MIN_POWER:
        raise ValueError(error)
    if sum(map(len, VoiceFrames(models.vad).speech(pcm))) < 2 * RATE:
        raise ValueError(error)
    return models.vector(pcm)


class SpeakerGate:
    def __init__(self, models, profile=None):
        self.models = models
        self.profile = profile
        self.previous = self.strong = self.weak = 0
        self.vad = VoiceFrames(models.vad) if profile is None else None
        self.elapsed_blocks = 0
        self.learning_blocks = 0
        self.voiced = []
        self.segments = []
        self.groups = []

    @property
    def expired(self):
        return self.profile is None and self.learning_blocks >= LEARNING_BUDGET

    def accept(self, packet):
        audio = packet["audio"]
        if (
            packet.get("video_frames")
            or packet.get("format") != "pcm_f32le"
            or packet.get("sample_rate_hz") != RATE
            or not isinstance(audio, str)
            or len(audio) > 60448
        ):
            raise ValueError("Invalid microphone block")
        pcm = np.frombuffer(base64.b64decode(audio, validate=True), "<f4")
        if len(pcm) not in (11333, 11334) or not np.isfinite(pcm).all():
            raise ValueError("Expected one 17/24 s microphone block")
        return bool(self.decide(pcm))

    def decide(self, pcm):
        audible = np.mean(pcm * pcm) >= MIN_POWER
        if self.profile is None:
            self.elapsed_blocks += 1
            # Keep VAD continuous, but only spend the budget on admitted speech.
            frames = list(self.vad.speech(pcm))
            speech = audible and len(frames) >= 3
            if speech and not self.expired:
                self.learning_blocks += 1
                self._learn(frames)
                if self.profile is not None or self.expired:
                    self.voiced.clear()
                    self.segments.clear()
                    self.groups.clear()
            # A new lock takes effect on the next block. Never replay startup audio.
            return speech

        score = float(self.profile @ self.models.vector(pcm)) if audible else 0
        active = score >= (0.28 if self.previous else OPEN)
        score = round(score, 4)
        self.weak = self.weak + 1 if active and score < OPEN else 0
        if self.weak > 3 or (self.strong >= 2 and self.previous - score > 0.30):
            active = False
            self.weak = 0
        self.strong = self.strong + 1 if active and score >= 0.60 else 0
        self.previous = score if active else 0
        return active

    def _learn(self, frames):
        # Cluster consecutive 0.8 s of voiced samples by cosine similarity.
        self.voiced.extend(f.copy() for f in frames)
        while len(self.voiced) >= 25:
            audio = np.concatenate(self.voiced[:25])
            del self.voiced[:25]
            v = self.models.vector(audio)
            scores = [float(v @ unit(sum(self.segments[i][1] for i in group))) for group in self.groups]
            if scores and max(scores) >= OPEN:
                group = self.groups[int(np.argmax(scores))]
            else:
                group = []
                self.groups.append(group)
            group.append(len(self.segments))
            self.segments.append((audio, v))

        count = len(self.segments)
        if self.elapsed_blocks < 7 or count < 3:
            return
        recent = next(g for g in self.groups if g[-1] == count - 1)
        if len(self.groups) > 1:
            # With competing speakers require a sustained majority turn.
            if self.elapsed_blocks < 10 or len(recent) / count < 0.60 or recent[-4:] != list(range(count - 4, count)):
                return
        self.profile = self.models.vector(np.concatenate([self.segments[i][0] for i in recent]))
        self.vad = None


class SpeakerWorker:
    """Keep the single active call's Torch and ONNX state in a dedicated CPU process."""

    def __init__(self):
        self.lock = threading.Lock()
        self.proc = subprocess.Popen(
            [os.environ.get("DUO_SPEAKER_PYTHON", sys.executable), "-u", __file__],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        self.request("ready")

    def request(self, command, data=None):
        with self.lock:
            self.proc.stdin.write(json.dumps([command, data]) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        if not line:
            raise OSError("声纹进程已退出")
        result = json.loads(line)
        if "error" in result:
            raise ValueError(result["error"])
        return result

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=10)


def run_worker():
    models = SpeakerModels(os.environ["DUO_CAM_MODEL"], os.environ["DUO_VAD_MODEL"])
    gate = None
    for line in sys.stdin:
        command, data = json.loads(line)
        result = {}
        try:
            if command == "start":
                gate = SpeakerGate(models, enroll(models, base64.b64decode(data)) if data is not None else None)
            elif command == "accept":
                result = dict(allowed=gate.accept(data), locked=gate.profile is not None, expired=gate.expired)
            elif command == "end":
                gate = None
        except ValueError as exc:
            result = dict(error=str(exc))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    run_worker()
