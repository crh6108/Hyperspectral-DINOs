"""
Variant 2 (EC2): continued (light) DINOv2 SSL pretraining on a PCA-tile subset.

Warm-starts ViT-L/14 from the official backbone and continues SSL for a short
schedule (configs/ssl_continued_vitl14.yaml), then you run scripts/infer.py with
the produced checkpoint for a qualitative A/B against the off-the-shelf variant.

What it does
------------
1. Carve a subset of the PCA tiles into ``data/ssl_subset`` (a fraction of tiles).
2. Download the official dinov2_vitl14 backbone and remap it into an
   SSLMetaArch-shaped checkpoint (student.backbone + teacher.backbone). SSL heads
   start random — expected for a light warm-start.
3. Re-exec under ``torchrun`` (upstream reads RANK/WORLD_SIZE from it), register
   the EODinoTiles dataset in-process, and call upstream ``dinov2.train.train.main``.

Usage (single GPU):
  conda run -n dinov2 python scripts/pretrain_ssl.py \
      --tiles data/pca_tiles --fraction 0.3 \
      --output outputs/ssl_vitl14 --gpus 1

Heavy step — run on an EC2 GPU with enough memory for ViT-L SSL (an 8 GB card
will likely OOM; drop train.batch_size_per_gpu or use a larger instance).
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CONFIG = ROOT / "configs" / "ssl_continued_vitl14.yaml"


# --------------------------------------------------------------------------- #
# Prep (rank-0, before torchrun)
# --------------------------------------------------------------------------- #
def _link_tiles(paths, subset: Path, prefix: str = "") -> int:
    """Symlink (copy as fallback) each tile into ``subset`` with an optional name prefix."""
    for p in paths:
        dest = subset / f"{prefix}{p.name}"
        try:
            dest.symlink_to(p.resolve())
        except (OSError, NotImplementedError):
            shutil.copy(p, dest)
    return len(paths)


def make_subset(tiles: Path, subset: Path, fraction: float, seed: int = 0,
                benchmark_tiles: Path | None = None,
                benchmark_fraction: float = 0.0) -> tuple[int, int]:
    """Rebuild ``subset`` from a ``fraction`` of the PCA tiles, optionally mixing in a
    ``benchmark_fraction`` of the HS benchmark tiles.

    Benchmark tiles are taken only from each scene's ``<scene>/tiles/`` dir, so the GT
    rasters under ``<scene>/labels/`` (``.npy``, which ``find_tiles`` would otherwise
    pick up) never leak into the unlabeled SSL pool. They are linked with a ``bench_``
    name prefix to avoid colliding with PCA tile names. Returns ``(n_pca, n_bench)``.
    """
    import numpy as np
    from eodino.dataset import find_tiles
    subset.mkdir(parents=True, exist_ok=True)
    for old in find_tiles(subset):
        old.unlink()
    rng = np.random.default_rng(seed)

    paths = find_tiles(tiles)
    k = max(1, int(round(fraction * len(paths))))
    pca = [paths[i] for i in rng.permutation(len(paths))[:k]]
    n_pca = _link_tiles(pca, subset)

    n_bench = 0
    if benchmark_tiles and benchmark_fraction > 0:
        bench_paths = [p for d in sorted(Path(benchmark_tiles).glob("*/tiles"))
                       for p in find_tiles(d)]
        if bench_paths:
            kb = max(1, int(round(benchmark_fraction * len(bench_paths))))
            bench = [bench_paths[i] for i in rng.permutation(len(bench_paths))[:kb]]
            n_bench = _link_tiles(bench, subset, prefix="bench_")
    return n_pca, n_bench


def _interp_pos_embed(pos, new_grid: int):
    """Resize a ViT ``pos_embed`` (1, 1+old**2, C) to (1, 1+new_grid**2, C).

    The official ViT-L/14 was trained at 518px (37x37 patch grid); the light SSL
    run uses 224px global crops (16x16). Bicubically interpolating the positional
    grid lets the warm-start keep positional information instead of dropping
    pos_embed on the shape mismatch (the model would otherwise reinit it random).
    """
    import math
    import torch
    cls, patch = pos[:, :1], pos[:, 1:]
    n = patch.shape[1]
    old = int(round(math.sqrt(n)))
    if old * old != n or old == new_grid:
        return pos
    c = patch.shape[-1]
    grid = patch.reshape(1, old, old, c).permute(0, 3, 1, 2).float()
    grid = torch.nn.functional.interpolate(
        grid, size=(new_grid, new_grid), mode="bicubic", align_corners=False)
    grid = grid.permute(0, 2, 3, 1).reshape(1, new_grid * new_grid, c).to(pos.dtype)
    return torch.cat([cls, grid], dim=1)


def _interp_patch_embed(w, new_patch: int):
    """Resize a patch_embed conv weight ``(C, 3, k, k)`` to ``(C, 3, new, new)``.

    The official backbone was trained at patch 14; warm-starting a model built
    with a different patch size needs the conv kernel resampled to that size, or
    the weight is dropped on the shape mismatch (reinit random). No-op when equal.
    """
    import torch
    k = w.shape[-1]
    if k == new_patch:
        return w
    resized = torch.nn.functional.interpolate(
        w.float(), size=(new_patch, new_patch), mode="bicubic", align_corners=False)
    return resized.to(w.dtype)


def _remap_backbone_sd(sd: dict, crop_size: int = 224, patch: int = 14) -> dict:
    """Backbone state_dict -> SSLMetaArch-shaped {student,teacher}.backbone.* dict.

    ``pos_embed`` is interpolated to the SSL global-crop grid (crop_size/patch) and
    ``patch_embed.proj`` to the target patch size, so both transfer instead of
    being dropped on the shape mismatch when ``patch`` differs from the official 14.
    """
    sd = sd.get("model", sd.get("teacher", sd)) if isinstance(sd, dict) else sd
    sd = {k.replace("backbone.", ""): v for k, v in sd.items()}
    new_grid = crop_size // patch
    remapped = {}
    for k, v in sd.items():
        if k == "pos_embed":
            v = _interp_pos_embed(v, new_grid)
        elif k == "patch_embed.proj.weight":
            v = _interp_patch_embed(v, patch)
        remapped[f"student.backbone.{k}"] = v
        remapped[f"teacher.backbone.{k}"] = v
    return remapped


def export_official_weights(
        model_name: str, dest: Path, crop_size: int = 224, patch: int = 14) -> Path:
    """Download official backbone, remap to student/teacher.backbone, save checkpoint."""
    import torch
    dest.parent.mkdir(parents=True, exist_ok=True)
    backbone = torch.hub.load("facebookresearch/dinov2", model_name, pretrained=True)
    torch.save({"model": _remap_backbone_sd(backbone.state_dict(), crop_size, patch)}, dest)
    return dest


def remap_local_weights(
        src: Path, dest: Path, crop_size: int = 224, patch: int = 14) -> Path:
    """Remap an already-downloaded backbone .pth (no network — air-gapped EC2).

    Reads the official ``dinov2_vitl14_pretrain.pth`` (a bare backbone state_dict)
    and writes the same SSLMetaArch-shaped checkpoint as export_official_weights.
    """
    import torch
    dest.parent.mkdir(parents=True, exist_ok=True)
    sd = torch.load(str(src), map_location="cpu")
    torch.save({"model": _remap_backbone_sd(sd, crop_size, patch)}, dest)
    return dest


# --------------------------------------------------------------------------- #
# Under torchrun: register dataset + hand off to upstream
# --------------------------------------------------------------------------- #
def run_training(config_file: str, output: str, opts: list[str]):
    from eodino import ssl_dataset
    ssl_dataset.register("EODinoTiles")  # teach upstream about our tiles

    sys.path.insert(0, str(ROOT / "external" / "dinov2"))
    from dinov2.train.train import get_args_parser, main  # type: ignore

    # Upstream setup() appends `train.output_dir=abspath(args.output_dir)` to the
    # opts LAST, overriding anything we pass via opts — so the output dir must go
    # through --output-dir, not train.output_dir=...
    argv = ["--config-file", config_file, "--output_dir", output, "--no-resume", *opts]
    args = get_args_parser(add_help=False).parse_args(argv)
    main(args)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tiles", default="data/pca_tiles")
    p.add_argument("--subset", default="data/ssl_subset")
    p.add_argument("--fraction", type=float, default=0.3)
    p.add_argument("--benchmark-tiles", default=None,
                   help="dir of prepared HS benchmark scenes (<scene>/tiles/*); a "
                        "fraction of these tiles is folded into the SSL subset when "
                        "--benchmark-fraction > 0. GT under <scene>/labels is ignored.")
    p.add_argument("--benchmark-fraction", type=float, default=0.0,
                   help="fraction of benchmark tiles to mix into SSL pretraining "
                        "(0 = none; the unlabeled pool is PCA tiles only)")
    p.add_argument("--model", default="dinov2_vitl14")
    p.add_argument("--local-weights", default=None,
                   help="remap this already-downloaded backbone .pth instead of "
                        "fetching from torch.hub (required on the air-gapped EC2)")
    p.add_argument("--weights", default="checkpoints/dinov2_vitl14_sslinit.pth")
    p.add_argument("--output", default="outputs/ssl_vitl14")
    p.add_argument("--global-crop-size", type=int, default=224,
                   help="must match crops.global_crops_size in the config; sets "
                        "the pos_embed interpolation target grid (size/patch-size)")
    p.add_argument("--patch-size", type=int, default=14, choices=[1, 2, 7, 14],
                   help="ViT patch-embedding size. Overrides student.patch_size in "
                        "the config, sets the pos_embed grid (crop/patch), and "
                        "resamples the official patch14 conv kernel to this size. "
                        "--global-crop-size must be divisible by this.")
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--config", default=str(CONFIG))
    # internal: set when we are the torchrun child
    p.add_argument("--_run", action="store_true", help=argparse.SUPPRESS)
    return p.parse_known_args()


def main():
    args, extra = parse_args()

    if args._run:
        # We are inside torchrun. `extra` carries the upstream opts overrides.
        run_training(args.config, args.output, extra)
        return

    if args.global_crop_size % args.patch_size != 0:
        raise SystemExit(
            f"--global-crop-size {args.global_crop_size} must be divisible by "
            f"--patch-size {args.patch_size}")

    # rank-0 prep
    n_pca, n_bench = make_subset(
        Path(args.tiles), Path(args.subset), args.fraction,
        benchmark_tiles=Path(args.benchmark_tiles) if args.benchmark_tiles else None,
        benchmark_fraction=args.benchmark_fraction)
    print(f"[prep] SSL subset: {n_pca} PCA + {n_bench} benchmark tiles -> {args.subset}")
    if args.local_weights:
        weights = remap_local_weights(
            Path(args.local_weights), Path(args.weights),
            args.global_crop_size, args.patch_size)
        print(f"[prep] local weights remapped -> {weights}")
    else:
        weights = export_official_weights(
            args.model, Path(args.weights), args.global_crop_size, args.patch_size)
        print(f"[prep] official weights remapped -> {weights}")

    # NB: output_dir is passed via --output-dir (see run_training), not opts.
    # student.patch_size goes through opts so the arch matches the remapped weights;
    # an explicit student.patch_size=... in `extra` still wins (appended last).
    opts = [
        f"train.dataset_path=EODinoTiles:root={args.subset}",
        f"MODEL.WEIGHTS={weights}",
        f"student.patch_size={args.patch_size}",
        *extra,  # forward raw upstream overrides, e.g. train.batch_size_per_gpu=8
    ]
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        f"--nproc_per_node={args.gpus}", "--standalone",
        str(Path(__file__).resolve()), "--_run",
        "--config", args.config, "--output", args.output, *opts,
    ]
    print("[launch]", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"[done] checkpoints under {args.output}")


if __name__ == "__main__":
    main()
