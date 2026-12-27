# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SolarX's immediate causal 5-code decode, using native spatial tile groups."""

import torch

from .exact_video import DuoExactVideoDecoder
from .solarx import TileStreamingDecoder


class DuoStreamingVideoDecoder(DuoExactVideoDecoder):
    def __init__(self, model, *, runtime, block=0):
        super().__init__(model)
        self.runtime = runtime
        self.runtime.reset()
        self._slice_host = None
        self.received = self.emitted = block

    def normalize(self, video):
        model = self.model
        device = next(model.parameters()).device
        z = video[None].to(device).float()
        return z * model.latents_std[None, :, None, None, None] + model.latents_mean[None, :, None, None, None]

    def _rgb(self, pixels):
        pixels = self.model.processor.revert_tensor(pixels.float())
        return (pixels[0].permute(1, 2, 3, 0).clamp(0, 1) * 255).round().to(torch.uint8).contiguous()

    def decode_latent(self, z, index, root):
        """All tiles participate. Only the reply rank needs a host copy."""
        with torch.autocast("cuda", enabled=False):
            pixels = self.runtime.push(z[:, :, index : index + 1])
            if not root:
                return None
            rgb = self._rgb(pixels)
        if not rgb.is_cuda:
            return rgb
        # The scheduler calls us again only after encoding consumes this view.
        # Reserve space for the largest slice, including when L0 has one frame.
        if self._slice_host is None:
            self._slice_host = torch.empty((4, *rgb.shape[1:]), dtype=rgb.dtype, device="cpu", pin_memory=True)
        host = self._slice_host[: len(rgb)]
        host.copy_(rgb)
        return host

    def _decode(self, parts, crop):
        z = self.normalize(parts[0])
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            pixels = torch.cat([self.runtime.push(z[:, :, i : i + 1]) for i in range(5)], dim=2)
            rgb = self._rgb(pixels)
        result = dict(block=self.emitted, frames=self._copy_rgb_to_cpu(rgb))
        self.emitted += 1
        return result


def make_streaming_runtime(model, group, *, use_graph=True):
    model.decoder.to(dtype=torch.bfloat16)
    model.post_quant_conv.to(dtype=torch.bfloat16)
    return TileStreamingDecoder(model, group=group, use_graph=use_graph)
