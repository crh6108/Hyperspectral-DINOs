"""
feature_pca — qualitative road/not-road visualization from DINOv2 features.

This is the FEATURE PCA (DINOv2 patch embeddings -> 3 components), distinct from
the INPUT PCA in :mod:`eodino.pca_dataset`. It exists purely for the qualitative
evaluation the project targets — there are no road labels.

Two products per tile:
  - road_mask  : KMeans(k=2) over patch embeddings -> a binary "road / not-road"
                 map. This is the primary deliverable. The user eyeballs which
                 cluster is road (helper picks the minority cluster by default).
  - feature_pca RGB overlay : embeddings -> 3 PCA comps -> RGB, upsampled and
                 blended over the input tile. Optional diagnostic — structures
                 (incl. roads) tend to separate by color. Cheap to keep alongside
                 the mask for sanity-checking.

Both variants (off-the-shelf vs continued-SSL) run this identically, so the
output panels are directly A/B comparable.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch


def feature_pca(tokens: torch.Tensor, n: int = 3) -> np.ndarray:
    """Patch tokens ``(Np, C)`` -> ``(Np, n)`` PCA components (numpy float32).

    Uses torch SVD so it runs on GPU tensors without a sklearn round-trip.
    """
    x = tokens.detach().float()
    x = x - x.mean(dim=0, keepdim=True)
    _, _, v = torch.pca_lowrank(x, q=min(n + 4, x.shape[1]))
    comps = (x @ v[:, :n]).cpu().numpy()
    return comps.astype(np.float32)


def _to_rgb(comps: np.ndarray, grid_hw: tuple[int, int]) -> np.ndarray:
    """(Np, 3) PCA comps -> (gh, gw, 3) uint8, per-channel 2-98 pct stretch."""
    gh, gw = grid_hw
    img = comps[:, :3].reshape(gh, gw, 3)
    out = np.zeros_like(img, dtype=np.uint8)
    for k in range(3):
        band = img[:, :, k]
        vmin, vmax = np.percentile(band, [2, 98])
        norm = np.clip((band - vmin) / (vmax - vmin + 1e-12), 0, 1) * 255.0
        out[:, :, k] = norm.astype(np.uint8)
    return out


def to_overlay(
    comps: np.ndarray,
    grid_hw: tuple[int, int],
    image: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Blend the feature-PCA RGB (upsampled to ``image`` size) over the tile.

    ``image`` is the ``(H, W, 3)`` uint8 input tile. Returns ``(H, W, 3)`` uint8.
    """
    from PIL import Image  # lazy

    rgb = _to_rgb(comps, grid_hw)
    up = np.asarray(Image.fromarray(rgb).resize(
        (image.shape[1], image.shape[0]), Image.BILINEAR))
    return (alpha * up + (1 - alpha) * image).astype(np.uint8)


def road_mask(
    tokens: torch.Tensor,
    grid_hw: tuple[int, int],
    road_cluster: Optional[int] = None,
) -> np.ndarray:
    """KMeans(k=2) over patch embeddings -> binary ``(gh, gw)`` uint8 mask.

    By default the minority cluster is labeled "road" (roads are a small fraction
    of most scenes); pass ``road_cluster`` to force a choice after eyeballing.
    """
    from sklearn.cluster import KMeans  # lazy

    gh, gw = grid_hw
    x = tokens.detach().cpu().float().numpy()
    labels = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(x)
    if road_cluster is None:
        road_cluster = int(np.argmin(np.bincount(labels, minlength=2)))
    mask = (labels == road_cluster).astype(np.uint8).reshape(gh, gw)
    return mask * 255


def save_panel(
    image: np.ndarray,
    overlay: np.ndarray,
    mask: np.ndarray,
    path: str | Path,
) -> Path:
    """Save a side-by-side [input | feature-PCA overlay | road mask] PNG."""
    from PIL import Image  # lazy

    h, w = image.shape[:2]
    mask_rgb = np.asarray(Image.fromarray(mask).resize((w, h), Image.NEAREST))
    mask_rgb = np.stack([mask_rgb] * 3, axis=-1)
    panel = np.concatenate([image, overlay, mask_rgb], axis=1)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(panel).save(dest)
    return dest
