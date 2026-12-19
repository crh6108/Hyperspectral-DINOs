"""
tiling -- cut a scene down to a whole number of patches.

DINOv2 looks at an image as a grid of square PATCHES (``--patch-size`` x ``--patch-size``
pixels, 14 for the official weights). In this project one TILE is exactly one patch:
one cell of that grid, one embedding vector.

  :func:`crop_box`  trims border rows/cols so height and width divide by the patch size
                    (centered: the odd pixel goes to the bottom/right).

Example (Salinas, patch 14): 512x217 -> crop rows 4 top / 4 bottom, cols 3 left / 4 right
-> 504x210 -> a 36x15 grid = 540 tiles.

The old per-patch labels and the random train/test split / CV folds over patches were retired
when evaluation became leave-one-scene-out (see ``eodino.road_decoder.loso_folds``); they are
kept in ``Old/src/eodino/tiling.py``.

Pure numpy: no torch, no sklearn, so it is easy to test on any machine.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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
