"""
dataset — torch Dataset over the PCA-tile dataset produced by
:mod:`eodino.pca_dataset` and stored on ARL S3.

Feeds both variants:
  - Variant 1 (off-the-shelf inference): iterate all tiles, extract features.
  - Variant 2 (SSL continued pretraining): train on a subset (see ``split``).

Tiles are ``(H, W, 3)`` uint8 ``.npy`` arrays (H, W already 14-divisible from
tiling). We resize to a /14-multiple square, scale to [0, 1], and ImageNet-
normalize — matching DINOv2's expected input statistics.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from . import aws

# DINOv2 was trained with ImageNet normalization.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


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
    """PCA tiles from a local directory (optionally synced from ARL S3).

    Parameters
    ----------
    root        : local dir containing ``tiles/*.npy`` (and ``manifest.json``).
    s3_prefix   : if given and ``root`` is empty, mirror this ARL prefix locally first.
    image_size  : square /14 side fed to DINOv2 (default 518).
    transform   : override the default preprocessing.
    """

    def __init__(
        self,
        root: str | Path,
        s3_prefix: Optional[str] = None,
        image_size: int = 518,
        transform: Optional[Callable] = None,
        aws_cfg: Optional[aws.AwsConfig] = None,
    ):
        self.root = Path(root)
        tiles_dir = self.root / "tiles"
        if s3_prefix and not (tiles_dir.exists() and any(tiles_dir.glob("*.npy"))):
            aws.sync_prefix(s3_prefix, self.root, aws_cfg)
        self.paths = sorted((self.root / "tiles").glob("*.npy"))
        if not self.paths:
            raise FileNotFoundError(f"no tiles under {self.root / 'tiles'}")
        self.transform = transform or default_transform(image_size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        path = self.paths[i]
        arr = np.load(path)                     # (H, W, 3) uint8
        tensor = self.transform(arr)            # (3, S, S) float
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
