"""
backbone — load a DINOv2 ViT and extract dense patch features.

The backbone is the shared feature extractor for both variants:
  - Variant 1 loads official ViT-L/14 pretrained weights via torch.hub.
  - Variant 2 loads a local checkpoint produced by continued SSL pretraining.

Loading reuses the vendored-submodule pattern from
``scripts/train_one_image.py`` (``torch.hub.load(SUBMODULE, ..., source="local")``),
so no network is needed for the *architecture* — only ``pretrained=True`` fetches
official weights.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

import torch

# Path to the vendored DINOv2 submodule (…/projects/dinov2/external/dinov2).
_HERE = Path(__file__).resolve()
SUBMODULE = _HERE.parents[2] / "external" / "dinov2"

# CLS/patch embedding width per ViT size.
EMB_DIM = {
    "dinov2_vits14": 384,
    "dinov2_vitb14": 768,
    "dinov2_vitl14": 1024,
    "dinov2_vitg14": 1536,
}


def device_auto() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_backbone(
    name: str = "dinov2_vitl14",
    pretrained: bool = True,
    source: str = "hub",
    checkpoint: Optional[str | Path] = None,
    device: Optional[torch.device] = None,
    patch_size: int = 14,
) -> torch.nn.Module:
    """Load a DINOv2 ViT in eval mode.

    Parameters
    ----------
    name       : one of ``EMB_DIM`` keys (default ViT-L/14).
    pretrained : fetch official weights (Variant 1). Ignored when ``checkpoint`` set.
    source     : ``"hub"`` downloads official weights; ``"local"`` builds the
                 architecture from the vendored submodule (no download).
    checkpoint : path to a local state_dict (Variant 2 — continued-SSL weights).
    patch_size : patch-embedding size for the ViT. The name (e.g. ``vitl14``) fixes
                 the arch *width/depth*; ``patch_size`` is a separate constructor
                 kwarg, so it can differ from the ``14`` in the name. Only 14 has
                 official pretrained weights, so ``source="hub", pretrained=True``
                 with ``patch_size != 14`` will fail on the strict weight load —
                 pass a matching local ``checkpoint`` for other patch sizes.
    """
    device = device or device_auto()

    if source == "local" or checkpoint is not None:
        model = torch.hub.load(
            str(SUBMODULE), name, source="local", pretrained=False, patch_size=patch_size)
    else:
        model = torch.hub.load(
            "facebookresearch/dinov2", name, pretrained=pretrained, patch_size=patch_size)

    if checkpoint is not None:
        # weights_only=False: DINOv2 training checkpoints embed numpy scalars
        # (iteration, etc.); these are our own artifacts, so it's safe.
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        state = state.get("model", state.get("teacher", state))  # tolerate wrappers
        state = _extract_backbone(state)
        state = _flatten_block_chunks(state)
        # If the checkpoint's patch_embed kernel differs from the model's patch
        # size (e.g. loading patch14 weights into a patch7 model), resample it so
        # load_state_dict doesn't error on the conv-weight shape mismatch.
        if "patch_embed.proj.weight" in state and hasattr(model, "patch_embed"):
            want_k = model.patch_embed.proj.weight.shape[-1]
            if state["patch_embed.proj.weight"].shape[-1] != want_k:
                state["patch_embed.proj.weight"] = _interp_patch_embed(
                    state["patch_embed.proj.weight"], want_k)
        # A continued-SSL checkpoint may store pos_embed at the SSL crop grid
        # (e.g. 224px -> 257 tokens) while inference builds the model at a larger
        # image size (518px -> 1370 tokens). The ViT interpolates pos_embed at
        # forward anyway, but load_state_dict still errors on the shape mismatch,
        # so interpolate it to the model's grid here.
        if "pos_embed" in state and hasattr(model, "pos_embed"):
            want = model.pos_embed.shape[1]
            if state["pos_embed"].shape[1] != want:
                state["pos_embed"] = _interp_pos_embed(state["pos_embed"], want)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"[backbone] loaded {checkpoint} "
                  f"(missing={len(missing)}, unexpected={len(unexpected)})")

    return model.to(device).eval()


def _extract_backbone(state: dict) -> dict:
    """Pull a plain ViT backbone state_dict out of a checkpoint.

    Handles three shapes:
      * DINOv2 SSLMetaArch training checkpoints (``model_*.rank_0.pth``), whose
        keys are prefixed ``teacher.backbone.`` / ``student.backbone.`` alongside
        ``*.dino_head.*`` and loss centers. The teacher (EMA) backbone is
        preferred — it's the standard choice for downstream feature extraction and
        is more stable than the student.
      * bare backbones prefixed only with ``backbone.`` (legacy behaviour).
      * already-flat backbones (the ``backbone.`` replace is then a no-op).
    """
    for prefix in ("teacher.backbone.", "student.backbone."):
        keys = [k for k in state if k.startswith(prefix)]
        if keys:
            return {k[len(prefix):]: state[k] for k in keys}
    return {k.replace("backbone.", ""): v for k, v in state.items()}


def _flatten_block_chunks(state: dict) -> dict:
    """Remap chunked ViT block keys (``block_chunks>0``) to flat keys.

    Continued-SSL training runs with ``student.block_chunks=4``, so blocks are
    grouped as ``blocks.{chunk}.{global_idx}.*`` — DINOv2 front-pads each chunk
    with ``nn.Identity`` so the second index is the *global* block index. The
    inference model builds flat (``block_chunks=0`` -> ``blocks.{idx}.*``), so
    dropping the chunk index yields matching keys. A no-op on flat checkpoints
    (e.g. the official weights), which never match the two-index pattern.
    """
    pat = re.compile(r"^blocks\.\d+\.(\d+)\.")
    return {pat.sub(r"blocks.\1.", k): v for k, v in state.items()}


def _interp_pos_embed(pos: torch.Tensor, want_tokens: int) -> torch.Tensor:
    """Resize a ViT ``pos_embed`` (1, 1+g0**2, C) to have ``want_tokens`` tokens.

    Keeps the leading CLS token and bicubically resamples the square patch grid.
    """
    import math

    cls, patch = pos[:, :1], pos[:, 1:]
    g0 = int(round(math.sqrt(patch.shape[1])))
    g1 = int(round(math.sqrt(want_tokens - 1)))
    if g0 * g0 != patch.shape[1] or g1 * g1 != want_tokens - 1 or g0 == g1:
        return pos
    c = patch.shape[-1]
    grid = patch.reshape(1, g0, g0, c).permute(0, 3, 1, 2).float()
    grid = torch.nn.functional.interpolate(
        grid, size=(g1, g1), mode="bicubic", align_corners=False)
    grid = grid.permute(0, 2, 3, 1).reshape(1, g1 * g1, c).to(pos.dtype)
    return torch.cat([cls, grid], dim=1)


def _interp_patch_embed(w: torch.Tensor, new_patch: int) -> torch.Tensor:
    """Resize a patch_embed conv weight ``(C, 3, k, k)`` to ``(C, 3, new, new)``.

    Bicubically resamples the spatial kernel so official patch14 weights can warm-
    start a model built with a different patch size. A no-op when ``k == new``.
    """
    k = w.shape[-1]
    if k == new_patch:
        return w
    resized = torch.nn.functional.interpolate(
        w.float(), size=(new_patch, new_patch), mode="bicubic", align_corners=False)
    return resized.to(w.dtype)


@torch.no_grad()
def patch_features(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Dense patch tokens for a batch of images.

    ``x`` is ``(B, 3, H, W)`` with H, W divisible by the model's patch size.
    Returns ``(B, Np, C)`` patch embeddings (CLS excluded) via
    ``get_intermediate_layers``.
    """
    x = x.to(next(model.parameters()).device)
    feats = model.get_intermediate_layers(x, n=1, reshape=False)[0]
    return feats  # (B, Np, C)


def grid_shape(image_hw: tuple[int, int], patch: int = 14) -> tuple[int, int]:
    """Patch-grid (rows, cols) for an image size, e.g. (518,518) -> (37, 37)."""
    h, w = image_hw
    return h // patch, w // patch
