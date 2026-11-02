"""
dataset — torch Dataset over the PCA tiles (local folder, or synced from ARL S3).

Feeds the inference script (``scripts/infer.py``) and, through ``find_tiles`` /
``load_tile``, the SSL bridge (``ssl_dataset.py``).

Tiles are ``(H, W, 3)`` uint8 images. The container isn't pinned, so the loader accepts
``.npy`` / ``.npz`` and common image formats (``.png`` / ``.jpg`` / ``.tif``).

Each tile reaches DINOv2 at its NATIVE size — there is no resize. The only change is a
centered crop (see :func:`eodino.tiling.crop_box`) that trims a few border rows/columns
so height and width are multiples of the patch size, then pixels are scaled to [0, 1]
and ImageNet-normalized (DINOv2's expected statistics).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from . import aws, pca_dataset, tiling

# DINOv2 was trained with ImageNet normalization.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Tile containers we can read (the upstream reducer may emit any of these).
TILE_EXTS = (".npy", ".npz", ".png", ".jpg", ".jpeg", ".tif", ".tiff")


def load_tile(path: str | Path) -> np.ndarray:
    """Load a tile as an ``(H, W, 3)`` uint8 array, regardless of container.

    Shared by the Dataset and the SSL bridge so every consumer reads tiles identically.
    """
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".npy":
        arr = np.load(path)
    elif ext == ".npz":
        with np.load(path) as z:
            arr = z[list(z.keys())[0]]          # first array in the archive
    else:
        from PIL import Image  # lazy
        arr = np.asarray(Image.open(path).convert("RGB"))
    arr = np.asarray(arr)
    if arr.ndim == 2:                            # grayscale -> 3 channels
        arr = np.stack([arr] * 3, axis=-1)
    if arr.dtype != np.uint8:                    # tolerate float tiles in [0,1] or [0,255]
        m = float(arr.max()) if arr.size else 0.0
        arr = (arr * 255.0 if m <= 1.0 else arr).clip(0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr[..., :3])


def find_tiles(root: str | Path) -> list[Path]:
    """All tile files under ``root`` (recursive), sorted; any supported ext."""
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in TILE_EXTS)


def default_transform() -> Callable:
    """``(H, W, 3)`` uint8 array -> ``(3, H, W)`` float tensor: [0,1] scale, then ImageNet-normalize.

    Written with plain torch (no torchvision) and with NO resize, so the model sees the
    scene at its real resolution.
    """
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    def transform(arr: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0   # HWC uint8 -> CHW [0,1]
        return (x - mean) / std

    return transform


class PCATileDataset(Dataset):
    """PCA tiles from a local dir, optionally synced from ARL S3 first.

    Parameters
    ----------
    root       : local dir the tiles live in (or are synced into).
    patch_size : the ViT patch size; every tile is center-cropped to a multiple of it.
    s3_prefix  : S3 prefix to mirror into ``root`` when ``root`` has no tiles yet.
                 ``None`` (default) uses the configured PCA source
                 (``EODINO_PCA_PREFIX``); pass ``False`` to never touch S3 and require
                 tiles already on disk.
    transform  : override the default preprocessing.

    ``ds[i]`` returns ``(tensor, meta)``. ``meta`` carries the tile's ``name``, ``path``,
    the cropped uint8 ``image`` (reused for the panels, so the file is read only once)
    and the :class:`~eodino.tiling.Crop` that says how many border pixels were removed.
    """

    def __init__(
        self,
        root: str | Path = "data/pca_tiles",
        patch_size: int = 14,
        s3_prefix: Optional[str | bool] = None,
        transform: Optional[Callable] = None,
    ):
        self.root = Path(root)
        self.patch_size = patch_size
        # Only touch S3 when allowed AND the local folder is still empty.
        if s3_prefix is not False and not find_tiles(self.root):
            prefix = s3_prefix if isinstance(s3_prefix, str) else pca_dataset.source_uri()
            aws.sync_prefix(prefix, self.root)
        self.paths = find_tiles(self.root)
        if not self.paths:
            raise FileNotFoundError(f"no tiles ({', '.join(TILE_EXTS)}) under {self.root}")
        self.transform = transform or default_transform()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        path = self.paths[i]
        arr = load_tile(path)                                    # (H, W, 3) uint8
        crop = tiling.crop_box(arr.shape[0], arr.shape[1], self.patch_size)
        arr = crop.apply(arr)                                    # trim to a patch multiple
        tensor = self.transform(arr)                             # (3, H, W) float
        return tensor, {"path": str(path), "name": path.stem, "image": arr, "crop": crop}
