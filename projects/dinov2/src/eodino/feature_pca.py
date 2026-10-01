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


def feature_pca(
    tokens: torch.Tensor, n: int = 3, fg: Optional[np.ndarray] = None
) -> np.ndarray:
    """Patch tokens ``(Np, C)`` -> ``(Np, n)`` PCA components (numpy float32).

    Uses torch SVD so it runs on GPU tensors without a sklearn round-trip. When
    ``fg`` (a ``(Np,)`` foreground mask) is given, the PCA basis is fit on
    foreground patches only, so all-zero background borders don't dominate the
    principal components. Components are still returned for every patch.
    """
    x = tokens.detach().float()
    fit = x
    if fg is not None:
        sel = torch.as_tensor(fg, device=x.device, dtype=torch.bool)
        if int(sel.sum()) >= n + 1:
            fit = x[sel]
    mean = fit.mean(dim=0, keepdim=True)
    _, _, v = torch.pca_lowrank(fit - mean, q=min(n + 4, x.shape[1]))
    comps = ((x - mean) @ v[:, :n]).cpu().numpy()
    return comps.astype(np.float32)


def _to_rgb(
    comps: np.ndarray, grid_hw: tuple[int, int], fg: Optional[np.ndarray] = None
) -> np.ndarray:
    """(Np, 3) PCA comps -> (gh, gw, 3) uint8, per-channel 2-98 pct stretch.

    With ``fg`` the percentile stretch is computed over foreground patches only
    (so background zeros don't compress the range) and background is forced black.
    """
    gh, gw = grid_hw
    img = comps[:, :3].reshape(gh, gw, 3)
    out = np.zeros_like(img, dtype=np.uint8)
    fg2 = fg.reshape(gh, gw) if fg is not None else None
    for k in range(3):
        band = img[:, :, k]
        sample = band[fg2] if (fg2 is not None and fg2.any()) else band
        vmin, vmax = np.percentile(sample, [2, 98])
        norm = np.clip((band - vmin) / (vmax - vmin + 1e-12), 0, 1) * 255.0
        out[:, :, k] = norm.astype(np.uint8)
    if fg2 is not None:
        out[~fg2] = 0
    return out


def to_overlay(
    comps: np.ndarray,
    grid_hw: tuple[int, int],
    image: np.ndarray,
    alpha: float = 0.5,
    fg: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Blend the feature-PCA RGB (upsampled to ``image`` size) over the tile.

    ``image`` is the ``(H, W, 3)`` uint8 input tile. Returns ``(H, W, 3)`` uint8.
    ``fg`` forwards the foreground mask so background stays black in the overlay.
    """
    from PIL import Image  # lazy

    rgb = _to_rgb(comps, grid_hw, fg=fg)
    up = np.asarray(Image.fromarray(rgb).resize(
        (image.shape[1], image.shape[0]), Image.BILINEAR))
    return (alpha * up + (1 - alpha) * image).astype(np.uint8)


# Categorical palette (tab10) for coloring KMeans segmentations when k > 2, so
# every cluster is visible and the user can eyeball which one is road.
_PALETTE = np.array([
    [ 31, 119, 180], [255, 127,  14], [ 44, 160,  44], [214,  39,  40],
    [148, 103, 189], [140,  86,  75], [227, 119, 194], [127, 127, 127],
    [188, 189,  34], [ 23, 190, 207],
], dtype=np.uint8)


def foreground_patch_mask(
    image: np.ndarray,
    grid_hw: tuple[int, int],
    thresh: int = 0,
    min_frac: float = 0.5,
) -> np.ndarray:
    """``(Np,)`` bool patch mask — True for real data, False for background.

    AVIRIS flight lines leave large all-zero borders outside the swath (the input
    PCA writes masked/background pixels as 0). A pixel is foreground if ANY channel
    exceeds ``thresh``; a patch is foreground if at least ``min_frac`` of its pixels
    are. Downstream steps use this to skip the borders entirely. Row-major order
    matches the ``(gh*gw, C)`` token layout.
    """
    from PIL import Image  # lazy

    gh, gw = grid_hw
    fg_pix = (image.max(axis=-1) > thresh).astype(np.float32)           # (H, W)
    frac = np.asarray(Image.fromarray(fg_pix).resize((gw, gh), Image.BILINEAR))
    return (frac >= min_frac).reshape(-1)                              # (Np,)


def _cluster(
    tokens: torch.Tensor, k: int, fg: Optional[np.ndarray] = None
) -> np.ndarray:
    """KMeans over foreground patch embeddings -> ``(Np,)`` int labels.

    Background patches (``fg`` False) are never fed to KMeans and get label ``-1``,
    so all-zero borders can't form their own cluster or skew the real ones.
    """
    from sklearn.cluster import KMeans  # lazy

    n = tokens.shape[0]
    labels = np.full(n, -1, dtype=np.int64)
    idx = np.arange(n) if fg is None else np.where(fg)[0]
    if idx.size == 0:
        return labels
    x = tokens[idx].detach().cpu().float().numpy()
    kk = min(k, idx.size)
    labels[idx] = KMeans(n_clusters=kk, n_init=10, random_state=0).fit_predict(x)
    return labels


def cluster_labels(
    tokens: torch.Tensor,
    grid_hw: tuple[int, int],
    k: int,
    fg: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Raw KMeans(``k``) labels as a ``(gh, gw)`` int map; background is ``-1``.

    Same clustering (and ``random_state``) as :func:`road_mask` /
    :func:`cluster_colormap`, exposed for quantitative scoring.
    """
    return _cluster(tokens, k, fg).reshape(grid_hw)


def road_mask(
    tokens: torch.Tensor,
    grid_hw: tuple[int, int],
    road_cluster: Optional[int] = None,
    k: int = 2,
    fg: Optional[np.ndarray] = None,
) -> np.ndarray:
    """KMeans(``k``) over foreground patch embeddings -> binary ``(gh, gw)`` mask.

    By default the minority (non-empty) cluster is labeled "road" (roads are a
    small fraction of most scenes); pass ``road_cluster`` to force a choice after
    eyeballing. Background patches (see :func:`foreground_patch_mask`) are always 0.
    """
    gh, gw = grid_hw
    labels = _cluster(tokens, k, fg)
    valid = labels >= 0
    if road_cluster is None:
        if valid.any():
            counts = np.bincount(labels[valid], minlength=k).astype(float)
            counts[counts == 0] = np.inf          # never pick an empty cluster
            road_cluster = int(np.argmin(counts))
        else:
            road_cluster = 0
    mask = ((labels == road_cluster) & valid).astype(np.uint8).reshape(gh, gw)
    return mask * 255


def cluster_colormap(
    tokens: torch.Tensor,
    grid_hw: tuple[int, int],
    k: int = 7,
    fg: Optional[np.ndarray] = None,
) -> np.ndarray:
    """KMeans(``k``) over foreground patch embeddings -> ``(gh, gw, 3)`` color map.

    Each cluster gets a distinct color; background patches are black. No cluster is
    pre-selected as road — eyeball the segmentation, then feed the chosen index
    back via ``--road-cluster`` for a clean binary mask.
    """
    gh, gw = grid_hw
    labels = _cluster(tokens, k, fg)
    valid = labels >= 0
    colored = np.zeros((tokens.shape[0], 3), dtype=np.uint8)   # background -> black
    colored[valid] = _PALETTE[labels[valid] % len(_PALETTE)]
    return colored.reshape(gh, gw, 3)


def save_panel(
    image: np.ndarray,
    overlay: np.ndarray,
    mask: np.ndarray,
    path: str | Path,
) -> Path:
    """Save a side-by-side [input | feature-PCA overlay | road mask] PNG."""
    from PIL import Image  # lazy

    h, w = image.shape[:2]
    if mask.ndim == 2:  # binary/grayscale road mask -> replicate to 3 channels
        m = np.asarray(Image.fromarray(mask).resize((w, h), Image.NEAREST))
        mask_rgb = np.stack([m] * 3, axis=-1)
    else:               # already an (h, w, 3) categorical color map
        mask_rgb = np.asarray(Image.fromarray(mask).resize((w, h), Image.NEAREST))
    panel = np.concatenate([image, overlay, mask_rgb], axis=1)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(panel).save(dest)
    return dest
