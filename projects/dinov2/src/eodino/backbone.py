"""
backbone — load a DINOv2 ViT and extract dense patch features.

The backbone is the shared feature extractor for every run:
  - With no ``checkpoint`` it loads Meta's official pretrained weights via torch.hub.
  - With a ``checkpoint`` it loads a local .pth file instead (Meta's weights staged on an
    air-gapped machine, or a checkpoint produced by continued SSL pretraining).

Loading reuses the vendored-submodule pattern from ``scripts/train_one_image.py``
(``torch.hub.load(SUBMODULE, ..., source="local")``), so no network is needed for the
*architecture* — only the official weights are downloaded.

The backbone is always FROZEN here: it only turns pixels into embeddings. Whatever is
learned from labels (the mlp / logreg / kmeans heads) lives in :mod:`eodino.metrics`.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Optional

import torch

# Path to the vendored DINOv2 submodule (…/projects/dinov2/external/dinov2).
_HERE = Path(__file__).resolve()
SUBMODULE = _HERE.parents[2] / "external" / "dinov2"


def device_auto() -> torch.device:
    """Use the GPU when there is one, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_backbone(
    name: str = "dinov2_vitl14",
    checkpoint: Optional[str | Path] = None,
    device: Optional[torch.device] = None,
    patch_size: int = 14,
    random_init: bool = False,
) -> torch.nn.Module:
    """Load a DINOv2 ViT in eval mode (frozen: used only to extract features).

    Parameters
    ----------
    name       : architecture name, e.g. ``dinov2_vitl14`` (S / B / L / g sizes exist).
    checkpoint : path to a local state_dict. ``None`` (default) downloads Meta's official
                 pretrained weights; a path builds the architecture from the vendored
                 submodule (no download) and loads that file into it.
    patch_size : patch-embedding size for the ViT. The name (e.g. ``vitl14``) fixes the
                 arch *width/depth*; ``patch_size`` is a separate constructor kwarg, so
                 it can differ from the ``14`` in the name. Only 14 has official
                 pretrained weights, so ``checkpoint=None`` with ``patch_size != 14``
                 will fail on the strict weight load — pass a matching local
                 ``checkpoint`` for other patch sizes.
    random_init: build the architecture with its RANDOM initial weights and load nothing (no
                 download, no file): the untrained-backbone control. Cannot be combined with
                 ``checkpoint``. Seed torch first (``torch.manual_seed``) for a repeatable init.
    """
    device = device or device_auto()
    if random_init and checkpoint is not None:
        raise ValueError("random_init builds untrained weights; it cannot be combined with a checkpoint")

    if checkpoint is not None or random_init:
        # Build the empty architecture locally; the weights come from the file below (or stay random).
        model = torch.hub.load(
            str(SUBMODULE), name, source="local", pretrained=False, patch_size=patch_size)
    else:
        # No file given: fetch Meta's pretrained weights from the hub.
        model = torch.hub.load(
            "facebookresearch/dinov2", name, pretrained=True, patch_size=patch_size)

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
                state["patch_embed.proj.weight"] = interp_patch_embed(
                    state["patch_embed.proj.weight"], want_k)
        # A continued-SSL checkpoint may store pos_embed at the SSL crop grid
        # (e.g. 224px -> 257 tokens) while the model is built for a bigger grid
        # (518px -> 1370 tokens). The ViT interpolates pos_embed at forward anyway,
        # but load_state_dict still errors on the shape mismatch, so interpolate it
        # to the model's grid here.
        if "pos_embed" in state and hasattr(model, "pos_embed"):
            want = model.pos_embed.shape[1]
            if state["pos_embed"].shape[1] != want:
                state["pos_embed"] = interp_pos_embed(state["pos_embed"], want)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"[backbone] loaded {checkpoint} "
                  f"(missing={len(missing)}, unexpected={len(unexpected)})")

    return model.to(device).eval()   # eval() = switch off training-only behaviour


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


def interp_pos_embed(pos: torch.Tensor, want_tokens: int) -> torch.Tensor:
    """Resize a ViT ``pos_embed`` (1, 1+g0**2, C) to have ``want_tokens`` tokens.

    Keeps the leading CLS token and bicubically resamples the square patch grid.
    Also used by ``scripts/pretrain_ssl.py`` when it warm-starts from Meta's weights.
    """
    cls, patch = pos[:, :1], pos[:, 1:]                        # CLS token vs patch grid
    g0 = int(round(math.sqrt(patch.shape[1])))                 # old grid side
    g1 = int(round(math.sqrt(want_tokens - 1)))                # new grid side
    if g0 * g0 != patch.shape[1] or g1 * g1 != want_tokens - 1 or g0 == g1:
        return pos                                             # not square / nothing to do
    c = patch.shape[-1]
    grid = patch.reshape(1, g0, g0, c).permute(0, 3, 1, 2).float()   # -> (1, C, g0, g0)
    grid = torch.nn.functional.interpolate(
        grid, size=(g1, g1), mode="bicubic", align_corners=False)
    grid = grid.permute(0, 2, 3, 1).reshape(1, g1 * g1, c).to(pos.dtype)
    return torch.cat([cls, grid], dim=1)


def interp_patch_embed(w: torch.Tensor, new_patch: int) -> torch.Tensor:
    """Resize a patch_embed conv weight ``(C, 3, k, k)`` to ``(C, 3, new, new)``.

    Bicubically resamples the spatial kernel so official patch14 weights can warm-
    start a model built with a different patch size. A no-op when ``k == new``.
    Also used by ``scripts/pretrain_ssl.py``.
    """
    k = w.shape[-1]
    if k == new_patch:
        return w
    resized = torch.nn.functional.interpolate(
        w.float(), size=(new_patch, new_patch), mode="bicubic", align_corners=False)
    return resized.to(w.dtype)


@torch.no_grad()   # no gradients needed: we only read features, never train the backbone
def patch_features(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Dense patch tokens for a batch of images.

    ``x`` is ``(B, 3, H, W)`` with H, W divisible by the model's patch size (the dataset
    crops to guarantee this). Returns ``(B, Np, C)`` float32 patch embeddings (CLS
    excluded), one row per patch in row-major order, via ``get_intermediate_layers``.

    On a GPU the forward pass runs in float16 ("autocast") to roughly halve memory: a
    whole scene is one image, and the biggest ones have ~7,000 patches. The returned
    tokens are converted back to float32 for the scikit-learn heads.
    """
    x = x.to(next(model.parameters()).device)
    use_fp16 = x.is_cuda                                       # fp16 only helps on a GPU
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16):
        feats = model.get_intermediate_layers(x, n=1, reshape=False)[0]
    return feats.float()  # (B, Np, C)


def grid_shape(image_hw: tuple[int, int], patch: int = 14) -> tuple[int, int]:
    """Patch-grid (rows, cols) for an image size, e.g. (504, 210) -> (36, 15)."""
    h, w = image_hw
    return h // patch, w // patch
