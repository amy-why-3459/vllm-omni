# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Worker-side patch packing and position buckets for MiniCPM-o 5.5."""

import numpy as np
import torch
from PIL import Image
from vllm.model_executor.models.idefics2_vision_model import Idefics2VisionEmbeddings

from .plugin import frame_grid


def normalize_pixels(pixels: torch.Tensor) -> torch.Tensor:
    """Normalize a private float32 buffer in the same order as the CPU processor."""
    return pixels.div_(255).sub_(0.5).div_(0.5)


def prepare_frame(frame: Image.Image, *, scaled_jpeg: bool = False, pinned_bytes: bool = False) -> dict:
    """Pack one RGB frame in row-major NaViT patch order.

    Keep the checkpoint's PIL bicubic resampling. Scaled JPEG decoding
    trades exact pixel values for lower processing latency.
    """
    rows, cols = frame_grid(*frame.size)
    patch = 14
    target = (cols * patch, rows * patch)
    if scaled_jpeg and frame.format == "JPEG":
        # Compute the grid before the scaled IDCT rounds odd dimensions up.
        frame.draft("RGB", target)
    if frame.mode != "RGB":
        frame = frame.convert("RGB")
    image = frame.resize(target, Image.Resampling.BICUBIC)
    patches = np.asarray(image).reshape(rows, patch, cols, patch, 3).transpose(4, 1, 0, 2, 3)
    if pinned_bytes:
        # Fill the final host buffer in patch order on the camera thread.
        # The GPU worker uploads one byte per channel before normalization.
        pixels = torch.empty(patches.shape, device="cpu", dtype=torch.uint8, pin_memory=True)
        np.copyto(pixels.numpy(), patches)
    else:
        pixels = normalize_pixels(torch.from_numpy(patches.astype(np.float32, order="C")))
    grid = torch.tensor([[rows, cols]], dtype=torch.long)
    return {"pixel_values": [[pixels.reshape(3, patch, -1)]], "tgt_sizes": [grid]}


class DuplexVisionEmbeddings(Idefics2VisionEmbeddings):
    """Map each patch to its NaViT bucket without floating-point boundaries."""

    def get_position_ids(self, patch_attention_mask, tgt_sizes=None):
        if tgt_sizes is None:
            return super().get_position_ids(patch_attention_mask)
        mask = patch_attention_mask.flatten(1)
        h, w = tgt_sizes.to(device=mask.device, dtype=torch.long).clamp_min(1).split(1, dim=1)
        indices = torch.arange(mask.shape[1], device=mask.device)
        side = self.num_patches_per_side
        rows = (indices // w) * side // h
        cols = (indices % w) * side // w
        return torch.where(mask, rows * side + cols, 0)


def encode_uniform_frames(model, pixels, sizes, graphs):
    """Run the native ViT with a fixed grid. All patches are valid, including after merging."""
    h, w = sizes[0].tolist()
    split = model.config.insert_layer_id + 1
    if split <= 0 or sizes.tolist() != [[h, w]] * len(pixels) or any(p.shape[-1] != 14 * h * w for p in pixels):
        return None

    def encode(batch, grid):
        mask = torch.ones((len(batch), 1, h * w), dtype=torch.bool, device=batch.device)
        hidden = model.vpm.embeddings(batch, patch_attention_mask=mask, tgt_sizes=grid)
        layers = model.vpm.encoder.layers
        hidden = model._run_vpm_layers(layers[:split], hidden, None, None)
        # The upstream merger copies each merged grid from the device to
        # the host. For these unpadded frames it is known before the call.
        merger = model.vit_merger
        merged = []
        for frame in hidden:
            frame = frame + merger._apply_window_attention(merger.layer_norm1(frame), h, w)
            merged.append(merger._apply_mlp_downsample(frame, h, w))
        hidden = model._run_vpm_layers(layers[split:], torch.stack(merged), None, None)
        return tuple(model.merger(model.vpm.post_layernorm(hidden), sizes // 2))

    return list(graphs.run((h, w), encode, torch.stack(pixels), sizes.to(pixels[0].device, non_blocking=True)))
