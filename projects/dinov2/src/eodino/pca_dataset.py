"""
pca_dataset — INPUT PCA stage (hyperspectral -> 3 channels), the shared
preprocessing that both DINOv2 variants consume.

This is *not* the feature PCA (DINOv2 embeddings -> 3 comps for visualization);
see :mod:`eodino.feature_pca` for that. Here we collapse the hundreds of AVIRIS-NG
reflectance bands down to 3 principal-component channels, exactly once, and land
the result as an ML-ready tile dataset on ARL S3.

Algorithm (integrated verbatim from the user's AVIRISPCA workflow)
------------------------------------------------------------------
Multi-pass, memory-safe over scenes that can exceed 9 GB. ENVI cubes are opened
as row-chunked memmaps, so a full cube never lands in RAM:

  PASS 1  StandardScaler.partial_fit   — global per-band stats over all scenes
  PASS 2  IncrementalPCA.partial_fit   — global PCA basis over all scenes
  PASS 3  transform each scene -> (H, W, 3), per-channel 2-98 pct -> uint8,
          background (nodata/NaN) -> 0

IncrementalPCA + memmap chunking is the default because granules are large. If a
scene set comfortably fits in memory a one-shot PCA is available via
``PcaConfig(incremental=False)`` (guarded — it materializes all valid pixels).

Tiling
------
Tiling happens *after* PCA, on the (H, W, 3) uint8 scene, at a size divisible by
14 so tiles map cleanly onto DINOv2's /14 patch grid (default 518 = 14*37).
All-background tiles are dropped.

Pipeline position
-----------------
    ORNL S3 (.hdr/.bin) --download--> local scratch --[PASS 1-3]--> (H,W,3) uint8
        --tile(14-divisible)--> tiles/*.npy --upload--> ARL S3 + manifest.json
"""
from __future__ import annotations

import gc
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from . import aws

# ==========================================================================  #
# Config
# ==========================================================================  #
@dataclass
class PcaConfig:
    n_components: int = 3          # -> 3 channels for DINOv2 RGB input
    chunk_rows: int = 300          # memmap row-chunk for PASS 1-3 (memory knob)
    batch_size: int = 1000         # IncrementalPCA minibatch
    data_ignore_value: float = -9999.0
    percentiles: tuple[float, float] = (2.0, 98.0)   # per-channel display stretch
    tile_size: int = 518           # 14 * 37; keep divisible by 14 for /14 patches
    drop_background_tiles: bool = True
    incremental: bool = True       # False -> one-shot sklearn PCA (needs RAM)


# ==========================================================================  #
# Granule I/O helpers (adapted from the user's find_pairs / open_cube)
# ==========================================================================  #
def find_pairs(folder: str | Path) -> list[tuple[Path, Path]]:
    """Locate matching ``.hdr`` + data (``.bin``/``.img``) pairs in a folder."""
    folder = Path(folder)
    pairs: list[tuple[Path, Path]] = []
    for hdr_path in sorted(folder.glob("*.hdr")):
        base = hdr_path.with_suffix("")
        for ext in (".bin", ".img"):
            bin_path = base.with_suffix(ext)
            if bin_path.exists():
                pairs.append((bin_path, hdr_path))
                break
        else:
            print(f"  WARNING: no matching data file for {hdr_path.name}")
    return pairs


def open_cube(bin_path: Path, hdr_path: Path):
    """Open an ENVI cube as a lazy memmap. Returns (img, cube, H, W, bands)."""
    from spectral.io import envi  # lazy (heavy optional dep)

    img = envi.open(str(hdr_path), str(bin_path))
    cube = img.open_memmap()
    height, width, bands = cube.shape
    return img, cube, height, width, bands


def valid_mask_for(X: np.ndarray, ignore_value: float) -> np.ndarray:
    """Row mask of pixels with no nodata / NaN / inf across bands."""
    mask = ~(X == ignore_value).any(axis=1)
    mask &= ~np.isnan(X).any(axis=1)
    mask &= ~np.isinf(X).any(axis=1)
    return mask


# ==========================================================================  #
# >>> USER INPUT-PCA CODE (integrated) — StandardScaler + IncrementalPCA <<<
# The three passes below are the user's AVIRISPCA workflow, refactored into
# functions and wired to project I/O. The math (global scaler, global IPCA basis,
# -9999 masking, 2-98 pct -> uint8, background -> 0) is unchanged.
# ==========================================================================  #
def fit_scaler(pairs: list[tuple[Path, Path]], cfg: PcaConfig):
    """PASS 1 — global StandardScaler across ALL scenes (row-chunked)."""
    from sklearn.preprocessing import StandardScaler  # lazy

    print("\nPass 1/3: Computing global statistics across all scenes...")
    scaler = StandardScaler()
    total_valid = total_pixels = 0

    for bin_path, hdr_path in pairs:
        _, cube, height, width, bands = open_cube(bin_path, hdr_path)
        print(f"  Scanning {bin_path.name} ({height}x{width}x{bands})")
        for start in range(0, height, cfg.chunk_rows):
            stop = min(start + cfg.chunk_rows, height)
            X = cube[start:stop].reshape(-1, bands).astype(np.float32)
            mask = valid_mask_for(X, cfg.data_ignore_value)
            total_valid += int(mask.sum())
            total_pixels += len(X)
            if mask.any():
                scaler.partial_fit(X[mask])
        del cube
        gc.collect()

    pct = 100 * total_valid / max(total_pixels, 1)
    print(f"Total valid pixels: {total_valid}/{total_pixels} ({pct:.1f}%)")
    return scaler


def fit_pca(pairs: list[tuple[Path, Path]], scaler, cfg: PcaConfig):
    """PASS 2 — global IncrementalPCA basis across ALL scenes (row-chunked).

    When ``cfg.incremental`` is False, accumulates all valid (scaled) pixels and
    fits a one-shot :class:`sklearn.decomposition.PCA` instead — only safe when
    the full valid-pixel matrix fits in RAM.
    """
    from sklearn.decomposition import PCA, IncrementalPCA  # lazy

    print("\nPass 2/3: Fitting global PCA basis...")
    if cfg.incremental:
        pca = IncrementalPCA(n_components=cfg.n_components, batch_size=cfg.batch_size)
        for bin_path, hdr_path in pairs:
            _, cube, height, width, bands = open_cube(bin_path, hdr_path)
            for start in range(0, height, cfg.chunk_rows):
                stop = min(start + cfg.chunk_rows, height)
                X = cube[start:stop].reshape(-1, bands).astype(np.float32)
                mask = valid_mask_for(X, cfg.data_ignore_value)
                if mask.any():
                    pca.partial_fit(scaler.transform(X[mask]))
            del cube
            gc.collect()
    else:
        buf = []
        for bin_path, hdr_path in pairs:
            _, cube, height, width, bands = open_cube(bin_path, hdr_path)
            X = cube.reshape(-1, bands).astype(np.float32)
            mask = valid_mask_for(X, cfg.data_ignore_value)
            buf.append(scaler.transform(X[mask]))
            del cube
            gc.collect()
        pca = PCA(n_components=cfg.n_components).fit(np.concatenate(buf, axis=0))
        del buf
        gc.collect()

    print("Explained variance ratio:", pca.explained_variance_ratio_)
    print("Cumulative variance:", np.cumsum(pca.explained_variance_ratio_))
    return pca


def transform_scene(bin_path: Path, hdr_path: Path, scaler, pca, cfg: PcaConfig) -> np.ndarray:
    """PASS 3 — transform one scene to an ML-ready (H, W, 3) uint8 array.

    NaN background is filled to 0; each PC channel is stretched to the 2-98
    percentile of its valid pixels and scaled to 0-255 (the user's convention).
    """
    _, cube, height, width, bands = open_cube(bin_path, hdr_path)
    print(f"  Transforming {bin_path.name}")
    n = cfg.n_components
    pca_cube = np.full((height, width, n), np.nan, dtype=np.float32)

    for start in range(0, height, cfg.chunk_rows):
        stop = min(start + cfg.chunk_rows, height)
        X = cube[start:stop].reshape(-1, bands).astype(np.float32)
        mask = valid_mask_for(X, cfg.data_ignore_value)
        if mask.any():
            pcs = pca.transform(scaler.transform(X[mask]))
            filled = np.full((len(X), n), np.nan, dtype=np.float32)
            filled[mask] = pcs
            pca_cube[start:stop] = filled.reshape(stop - start, width, n)

    ml_ready = np.zeros_like(pca_cube, dtype=np.uint8)
    lo, hi = cfg.percentiles
    for k in range(n):
        band = pca_cube[:, :, k]
        valid = band[~np.isnan(band)]
        if valid.size == 0:
            continue
        vmin, vmax = np.percentile(valid, [lo, hi])
        band_clipped = np.clip(band, vmin, vmax)
        band_norm = (band_clipped - vmin) / (vmax - vmin + 1e-12) * 255.0
        band_norm = np.nan_to_num(band_norm, nan=0.0)  # background -> 0
        ml_ready[:, :, k] = band_norm.astype(np.uint8)

    del cube, pca_cube
    gc.collect()
    return ml_ready
# ==========================================================================  #
# >>> END USER INPUT-PCA CODE <<<
# ==========================================================================  #


# ==========================================================================  #
# Tiling (AFTER PCA) — 14-divisible tiles for DINOv2's /14 patch grid
# ==========================================================================  #
def tile(arr: np.ndarray, size: int, drop_background: bool = True) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield ``(row, col, tile)`` non-overlapping ``size x size x C`` tiles.

    ``size`` should be a multiple of 14. The right/bottom remainder that cannot
    fill a full tile is dropped (keeps every tile exactly 14-divisible). All-zero
    (background) tiles are skipped when ``drop_background``.
    """
    if size % 14 != 0:
        raise ValueError(f"tile_size must be divisible by 14, got {size}")
    h, w = arr.shape[:2]
    for r in range(0, h - size + 1, size):
        for c in range(0, w - size + 1, size):
            t = arr[r:r + size, c:c + size]
            if drop_background and not t.any():
                continue
            yield r, c, t


# ==========================================================================  #
# Orchestrator
# ==========================================================================  #
def run(
    granule_uris: list[str],
    out_prefix: Optional[str] = None,
    scratch: str | Path = "data/aviris_scratch",
    local_out: str | Path = "data/pca_tiles",
    cfg: Optional[PcaConfig] = None,
    aws_cfg: Optional[aws.AwsConfig] = None,
    upload_to_s3: bool = True,
) -> dict:
    """Full stage-1 build: download -> 3-pass PCA -> tile -> save/upload + manifest.

    Parameters
    ----------
    granule_uris : list of ``s3://ornl-cumulus-.../*.hdr`` and ``*.bin`` URIs.
    out_prefix   : ARL destination, e.g. ``s3://<arl-bucket>/crh6108/pca_tiles/v1``.
                   Defaults to ``<arl_uri>/pca_tiles/v1``.
    scratch      : local dir for downloaded granules (needs room for >9 GB cubes).
    local_out    : local dir for produced tiles + model + manifest.
    upload_to_s3 : mirror local_out to ``out_prefix`` on ARL when True.
    """
    import joblib  # lazy

    cfg = cfg or PcaConfig()
    aws_cfg = aws_cfg or aws.AwsConfig.from_env()
    out_prefix = out_prefix or aws_cfg.arl_uri("pca_tiles", "v1")
    scratch, local_out = Path(scratch), Path(local_out)
    (local_out / "tiles").mkdir(parents=True, exist_ok=True)

    # 1. download granules from ORNL DAAC to local scratch (memmap needs disk)
    print(f"Downloading {len(granule_uris)} objects from ORNL S3 -> {scratch}")
    aws.download_earthdata(granule_uris, scratch, aws_cfg)
    pairs = find_pairs(scratch)
    if not pairs:
        raise RuntimeError(f"No .hdr/.bin pairs found under {scratch}")
    print(f"Found {len(pairs)} scene(s)")

    # 2. global scaler + PCA basis (PASS 1 & 2)
    scaler = fit_scaler(pairs, cfg)
    pca = fit_pca(pairs, scaler, cfg)
    joblib.dump({"scaler": scaler, "pca": pca, "cfg": asdict(cfg)},
                local_out / "pca_model.joblib")

    # 3. transform each scene (PASS 3) and tile the result
    print("\nPass 3/3: Transform + tile each scene...")
    manifest: dict = {
        "out_prefix": out_prefix,
        "config": asdict(cfg),
        "explained_variance_ratio": [float(x) for x in pca.explained_variance_ratio_],
        "scenes": [],
    }
    n_tiles = 0
    for bin_path, hdr_path in pairs:
        scene = transform_scene(bin_path, hdr_path, scaler, pca, cfg)
        stem = bin_path.stem
        scene_tiles = 0
        for r, c, t in tile(scene, cfg.tile_size, cfg.drop_background_tiles):
            fname = f"{stem}_r{r:05d}_c{c:05d}.npy"
            np.save(local_out / "tiles" / fname, t)
            scene_tiles += 1
        manifest["scenes"].append(
            {"scene": stem, "shape": list(scene.shape), "tiles": scene_tiles}
        )
        n_tiles += scene_tiles
        print(f"    {stem}: {scene_tiles} tiles")
        del scene
        gc.collect()

    manifest["n_tiles"] = n_tiles
    (local_out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nWrote {n_tiles} tiles to {local_out}")

    # 4. upload the tile dataset + model + manifest to ARL S3
    if upload_to_s3:
        print(f"Uploading dataset -> {out_prefix}")
        for f in sorted((local_out).rglob("*")):
            if f.is_file():
                rel = f.relative_to(local_out).as_posix()
                aws.upload(f, f"{out_prefix.rstrip('/')}/{rel}", aws_cfg)
        print("Upload complete.")

    return manifest
