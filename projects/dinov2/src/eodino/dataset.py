"""
dataset — torch Dataset over the pre-tiled PCA tiles synced from ARL S3.

Feeds both variants:
  - Variant 1 (off-the-shelf inference): iterate all tiles, extract features.
  - Variant 2 (SSL continued pretraining): train on a subset (see ``split``).

Tiles are already 14-divisible, DINOv2-ready ``(H, W, 3)`` uint8 images produced
upstream. The container isn't pinned, so the loader accepts ``.npy`` / ``.npz`` and
common image formats (``.png`` / ``.jpg`` / ``.tif``). We resize to a /14-multiple
square, scale to [0, 1], and ImageNet-normalize (DINOv2's expected statistics).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from . import aws, pca_dataset

# DINOv2 was trained with ImageNet normalization.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Tile containers we can read (the upstream reducer may emit any of these).
TILE_EXTS = (".npy", ".npz", ".png", ".jpg", ".jpeg", ".tif", ".tiff")


def load_tile(path: str | Path) -> np.ndarray:
    """Load a tile as an ``(H, W, 3)`` uint8 array, regardless of container.

    Shared by the Dataset, the SSL bridge, and the inference overlay so every
    consumer reads tiles identically.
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


def default_transform(image_size: int = 518):
    """Resize -> [0,1] -> ImageNet-normalize. ``image_size`` must be /14."""
    if image_size % 14 != 0:
        raise ValueError(f"image_size must be divisible by 14, got {image_size}")
    import torchvision.transforms as T  # lazy

    return T.Compose([
        T.ToTensor(),                                  # HWC uint8 -> CHW float [0,1]
        T.Resize((image_size, image_size), antialias=True),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class PCATileDataset(Dataset):
    """Pre-tiled PCA tiles from a local dir, optionally synced from ARL S3.

    Parameters
    ----------
    root        : local dir the tiles live in (or are synced into).
    s3_prefix   : ARL prefix to mirror if ``root`` has no tiles yet. Defaults to
                  the configured PCA source (``EODINO_PCA_PREFIX``); pass ``False``
                  to disable syncing and require tiles already on disk.
    image_size  : square /14 side fed to DINOv2 (default 518).
    transform   : override the default preprocessing.
    """

    def __init__(
        self,
        root: str | Path = "data/pca_tiles",
        s3_prefix: Optional[str | bool] = None,
        image_size: int = 518,
        transform: Optional[Callable] = None,
        aws_cfg: Optional[aws.AwsConfig] = None,
    ):
        self.root = Path(root)
        if s3_prefix is not False and not find_tiles(self.root):
            prefix = s3_prefix if isinstance(s3_prefix, str) else pca_dataset.source_uri(aws_cfg)
            aws.sync_prefix(prefix, self.root, aws_cfg)
        self.paths = find_tiles(self.root)
        if not self.paths:
            raise FileNotFoundError(f"no tiles ({', '.join(TILE_EXTS)}) under {self.root}")
        self.transform = transform or default_transform(image_size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        path = self.paths[i]
        arr = load_tile(path)                    # (H, W, 3) uint8
        tensor = self.transform(arr)             # (3, S, S) float
        return tensor, {"path": str(path), "name": path.stem}


def split(dataset: PCATileDataset, fraction: float, seed: int = 0):
    """Deterministically carve a ``fraction`` subset (for SSL pretraining).

    Returns ``(subset, remainder)`` as ``torch.utils.data.Subset`` views.
    """
    from torch.utils.data import Subset  # lazy

    n = len(dataset)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).tolist()
    k = int(round(fraction * n))
    return Subset(dataset, perm[:k]), Subset(dataset, perm[k:])
