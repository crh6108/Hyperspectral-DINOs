"""
tiling — cut a scene down to a whole number of patches, then split those patches.

DINOv2 looks at an image as a grid of square PATCHES (``--patch-size`` x ``--patch-size``
pixels, 14 for the official weights). In this project one TILE is exactly one patch:
one cell of that grid, one embedding vector, one label, one train-or-test assignment.

The steps, in the order they happen:

  1. :func:`crop_box`      trim border rows/cols so height and width divide by the patch
                           size (centered: the odd pixel goes to the bottom/right).
  2. :func:`patch_labels`  turn a per-pixel label raster into one label per patch.
  3. :func:`split_patches` / :func:`make_folds`
                           randomly assign patches to train / test (or to CV folds).

Example (Salinas, patch 14): 512x217 -> crop rows 4 top / 4 bottom, cols 3 left / 4 right
-> 504x210 -> a 36x15 grid = 540 tiles -> 70:30 split = 378 train / 162 test.

Pure numpy: no torch, no sklearn, so it is easy to test on any machine.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

# A patch needs at least this share of its pixels labeled to get a label of its own.
# Below it, the patch is "unlabeled" and is ignored by training and scoring.
MIN_LABELED_FRAC = 0.5


# --------------------------------------------------------------------------- #
# 1. Cropping
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Crop:
    """How an ``h x w`` image was trimmed so both sides divide by ``patch``."""
    h: int          # original height
    w: int          # original width
    patch: int      # patch size the crop was made for
    top: int        # rows removed from the top
    bottom: int     # rows removed from the bottom
    left: int       # columns removed from the left
    right: int      # columns removed from the right

    @property
    def kept_h(self) -> int:
        return self.h - self.top - self.bottom

    @property
    def kept_w(self) -> int:
        return self.w - self.left - self.right

    @property
    def grid(self) -> tuple[int, int]:
        """Patch grid (rows, cols) of the cropped image."""
        return self.kept_h // self.patch, self.kept_w // self.patch

    @property
    def removed_px(self) -> int:
        """Total pixels thrown away by the crop."""
        return self.h * self.w - self.kept_h * self.kept_w

    def apply(self, arr: np.ndarray) -> np.ndarray:
        """Crop any array whose first two axes are (H, W): an image or a label raster."""
        return arr[self.top:self.h - self.bottom, self.left:self.w - self.right]

    def to_dict(self) -> dict:
        """Plain-python summary, written to ``tiling.json`` and read by the workbook."""
        gh, gw = self.grid
        return {
            "patch_size": self.patch,
            "original_shape": [self.h, self.w],
            "kept_shape": [self.kept_h, self.kept_w],
            "removed_top": self.top, "removed_bottom": self.bottom,
            "removed_left": self.left, "removed_right": self.right,
            "removed_px": self.removed_px,
            "removed_pct": round(100.0 * self.removed_px / (self.h * self.w), 3),
            "grid": [gh, gw],
            "tiles": gh * gw,
        }


def crop_box(h: int, w: int, patch: int) -> Crop:
    """Centered crop so ``h`` and ``w`` become multiples of ``patch``.

    The leftover ``dim % patch`` rows (or columns) are split between both ends; when the
    leftover is odd, the extra pixel is taken from the bottom/right.
    """
    if h < patch or w < patch:
        raise ValueError(f"{h}x{w} image is smaller than one {patch}x{patch} patch")
    extra_h, extra_w = h % patch, w % patch
    top, left = extra_h // 2, extra_w // 2
    return Crop(h, w, patch, top, extra_h - top, left, extra_w - left)


def summarize_crops(crops: list[Crop], prepared: dict | None = None) -> dict:
    """One scene-level "how many pixels did we throw away" record, for the results workbook.

    ``crops`` are the crops made when the images were loaded for inference. They are
    usually all zeros, because ``scripts/prepare_hs_benchmarks.py`` already cropped the
    scene and saved what it removed in ``tiling.json``; pass that file's contents as
    ``prepared`` and the two are added together, measured against the ORIGINAL scene.
    """
    if not crops:
        raise ValueError("no crops to summarize")
    if prepared is not None and len(crops) != 1:
        raise ValueError("a prepared tiling.json describes one image, got several crops")
    sides = {s: sum(getattr(c, s) for c in crops) for s in ("top", "bottom", "left", "right")}
    kept_px = sum(c.kept_h * c.kept_w for c in crops)
    if prepared is not None:
        original_shape = list(prepared["original_shape"])
        original_px = original_shape[0] * original_shape[1]
        for s in sides:                                    # prepare-time removal + run-time removal
            sides[s] += prepared[f"removed_{s}"]
    else:
        original_px = sum(c.h * c.w for c in crops)
        original_shape = [crops[0].h, crops[0].w] if len(crops) == 1 else None
    removed = original_px - kept_px
    return {
        "patch_size": crops[0].patch,
        "n_images": len(crops),
        "original_shape": original_shape,                  # None when several images are pooled
        "kept_shape": [crops[0].kept_h, crops[0].kept_w] if len(crops) == 1 else None,
        **{f"removed_{s}": v for s, v in sides.items()},
        "removed_px": removed,
        "removed_pct": round(100.0 * removed / original_px, 3),
    }


# --------------------------------------------------------------------------- #
# 2. Per-patch labels
# --------------------------------------------------------------------------- #
def patch_labels(gt: np.ndarray, patch: int, class_ids) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel label raster -> one label per patch (majority vote).

    ``gt`` is an already-cropped ``(H, W)`` int raster (0 = unlabeled); ``H`` and ``W``
    must divide by ``patch``. Returns two flat arrays of length ``grid_rows * grid_cols``
    in row-major order, which is the same order as DINOv2's patch tokens:

      * ``labels`` : the most common class id among the patch's labeled pixels (ties go
                     to the lowest id), or ``-1`` if fewer than ``MIN_LABELED_FRAC`` of
                     the patch's pixels are labeled.
      * ``purity`` : the share of the labeled pixels that belong to that winning class
                     (1.0 = the patch is all one class). Mixed patches cap the accuracy
                     any model can reach, so this is reported next to the results.
    """
    if gt.shape[0] % patch or gt.shape[1] % patch:
        raise ValueError(f"label raster {gt.shape} is not a multiple of patch {patch}; crop it first")
    gh, gw = gt.shape[0] // patch, gt.shape[1] // patch
    ids = np.asarray(sorted(int(c) for c in class_ids))
    # For every class, count its pixels inside each patch:
    # reshape(gh, patch, gw, patch) groups the pixels of each patch together, and
    # summing over axes 1 and 3 collapses each patch to a single number.
    counts = np.stack([(gt == c).reshape(gh, patch, gw, patch).sum(axis=(1, 3)) for c in ids])
    total = counts.sum(axis=0)                       # labeled pixels per patch
    winner = counts.argmax(axis=0)                   # index of the majority class
    ok = (total > 0) & (total / patch ** 2 >= MIN_LABELED_FRAC)
    labels = np.where(ok, ids[winner], -1).astype(np.int64)
    purity = np.where(ok, counts.max(axis=0) / np.maximum(total, 1), 0.0)
    return labels.reshape(-1), purity.reshape(-1)


# --------------------------------------------------------------------------- #
# 3. Train / test split and CV folds
# --------------------------------------------------------------------------- #
def _test_share(train: float, test: float) -> Fraction:
    """Exact test fraction from a ratio like 70:30 (Fractions avoid float rounding)."""
    train, test = Fraction(str(train)), Fraction(str(test))
    if train <= 0 or test <= 0:
        raise ValueError(f"split ratio must be positive, got {train}:{test}")
    return test / (train + test)


def split_patches(n: int, train: float, test: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Randomly assign ``n`` patches to train and test, as close to ``train:test`` as possible.

    Returns ``(train_idx, test_idx)``, sorted index arrays. The test count is rounded
    half-up, so a close call (e.g. 5 patches at 70:30 = 1.5 test) goes to TEST. Each side
    always gets at least one patch.
    """
    if n < 2:
        raise ValueError(f"need at least 2 patches to split, got {n}")
    n_test = math.floor(n * _test_share(train, test) + Fraction(1, 2))   # round half up
    n_test = min(max(n_test, 1), n - 1)
    order = np.random.default_rng(seed).permutation(n)                   # random shuffle
    return np.sort(order[n_test:]), np.sort(order[:n_test])


def make_folds(n: int, train: float, test: float, cv: int, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """The list of ``(train_idx, test_idx)`` folds to evaluate.

    * ``cv == 0`` : one fold, a plain random split (:func:`split_patches`).
    * ``cv == 1`` : k-fold cross-validation with ``k = round(1 / test_share)`` (70:30 ->
      3 folds), clamped to ``[2, n]``. Patches are shuffled once and cut into k parts of
      near-equal size; each part is the test set once, so every patch is tested exactly once.
    """
    if not cv:
        return [split_patches(n, train, test, seed)]
    if n < 2:
        raise ValueError(f"need at least 2 patches for CV, got {n}")
    k = math.floor(1 / _test_share(train, test) + Fraction(1, 2))        # round half up
    k = min(max(k, 2), n)
    parts = np.array_split(np.random.default_rng(seed).permutation(n), k)
    folds = []
    for i, part in enumerate(parts):
        rest = np.concatenate([p for j, p in enumerate(parts) if j != i])
        folds.append((np.sort(rest), np.sort(part)))
    return folds
