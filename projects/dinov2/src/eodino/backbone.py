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
) -> torch.nn.Module:
    """Load a DINOv2 ViT in eval mode.

    Parameters
    ----------
    name       : one of ``EMB_DIM`` keys (default ViT-L/14).
    pretrained : fetch official weights (Variant 1). Ignored when ``checkpoint`` set.
    source     : ``"hub"`` downloads official weights; ``"local"`` builds the
                 architecture from the vendored submodule (no download).
    checkpoint : path to a local state_dict (Variant 2 — continued-SSL weights).
    """
    device = device or device_auto()

    if source == "local" or checkpoint is not None:
        model = torch.hub.load(str(SUBMODULE), name, source="local", pretrained=False)
    else:
        model = torch.hub.load("facebookresearch/dinov2", name, pretrained=pretrained)

    if checkpoint is not None:
        state = torch.load(str(checkpoint), map_location="cpu")
        state = state.get("model", state.get("teacher", state))  # tolerate wrappers
        state = {k.replace("backbone.", ""): v for k, v in state.items()}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"[backbone] loaded {checkpoint} "
                  f"(missing={len(missing)}, unexpected={len(unexpected)})")

    return model.to(device).eval()


@torch.no_grad()
def patch_features(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Dense patch tokens for a batch of images.

    ``x`` is ``(B, 3, H, W)`` with H, W divisible by 14. Returns ``(B, Np, C)``
    patch embeddings (CLS token excluded) via ``get_intermediate_layers``.
    """
    x = x.to(next(model.parameters()).device)
    feats = model.get_intermediate_layers(x, n=1, reshape=False)[0]
    return feats  # (B, Np, C)


def grid_shape(image_hw: tuple[int, int], patch: int = 14) -> tuple[int, int]:
    """Patch-grid (rows, cols) for an image size, e.g. (518,518) -> (37, 37)."""
    h, w = image_hw
    return h // patch, w // patch
