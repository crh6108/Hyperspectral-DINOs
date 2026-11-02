"""
ssl_dataset — bridge the PCA tiles into upstream DINOv2's SSL training.

Upstream expects datasets that subclass ``ExtendedVisionDataset`` and return raw
image *bytes* from ``get_image_data`` (decoded to PIL by its ImageDataDecoder).
Our pre-tiled PCA tiles are ``(H, W, 3)`` uint8 images in any supported container
(``.npy`` / ``.npz`` / ``.png`` / ...); we read them with the shared
:func:`eodino.dataset.load_tile` and PNG-encode on the fly — no duplicate export.

``register()`` monkeypatches upstream's ``_parse_dataset_str`` so a config can say
``train.dataset_path: EODinoTiles:root=<tiles dir>`` without editing the vendored
submodule.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from .dataset import find_tiles, load_tile


def _ensure_submodule_on_path() -> None:
    """Make Meta's `dinov2` package importable (it lives in external/dinov2)."""
    import sys
    sub = Path(__file__).resolve().parents[2] / "external" / "dinov2"
    if str(sub) not in sys.path:
        sys.path.insert(0, str(sub))


def make_dataset_class():
    """Build the ``PCATilesSSL`` class (deferred: needs upstream importable)."""
    _ensure_submodule_on_path()
    from dinov2.data.datasets.extended import ExtendedVisionDataset  # type: ignore

    class PCATilesSSL(ExtendedVisionDataset):
        """DINOv2 SSL dataset over pre-tiled PCA tiles under ``root`` (labels unused)."""

        def __init__(self, *, root: str, transform=None, target_transform=None, **kw):
            super().__init__(root=root, transform=transform,
                             target_transform=target_transform)
            self.paths = find_tiles(root)                # every image file under root
            if not self.paths:
                raise FileNotFoundError(f"no tiles under {root}")

        def get_image_data(self, index: int) -> bytes:
            from PIL import Image  # lazy
            arr = load_tile(self.paths[index])          # (H, W, 3) uint8
            buf = io.BytesIO()                          # an in-memory "file"
            Image.fromarray(arr).save(buf, format="PNG")
            return buf.getvalue()                       # the PNG bytes upstream expects

        def get_target(self, index: int) -> Any:
            return 0                                    # SSL: labels unused

        def __len__(self) -> int:
            return len(self.paths)

    return PCATilesSSL


def register(name: str = "EODinoTiles") -> None:
    """Teach upstream ``_parse_dataset_str`` about ``name:root=...`` tiles."""
    _ensure_submodule_on_path()
    from dinov2.data import loaders  # type: ignore

    cls = make_dataset_class()
    original = loaders._parse_dataset_str                # keep Meta's own parser as the fallback

    def patched(dataset_str: str):
        # "EODinoTiles:root=data/x" -> (our class, {"root": "data/x"})
        if dataset_str.split(":")[0] == name:
            kwargs = dict(tok.split("=") for tok in dataset_str.split(":")[1:])
            return cls, kwargs
        return original(dataset_str)                     # anything else: Meta's normal behaviour

    loaders._parse_dataset_str = patched                 # swap in our version
