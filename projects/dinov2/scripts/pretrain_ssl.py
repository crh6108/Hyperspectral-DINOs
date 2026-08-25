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
def make_subset(tiles: Path, subset: Path, fraction: float, seed: int = 0) -> int:
    import numpy as np
    from eodino.dataset import find_tiles
    subset.mkdir(parents=True, exist_ok=True)
    for old in find_tiles(subset):
        old.unlink()
    paths = find_tiles(tiles)
    rng = np.random.default_rng(seed)
    k = max(1, int(round(fraction * len(paths))))
    for p in [paths[i] for i in rng.permutation(len(paths))[:k]]:
        try:
            (subset / p.name).symlink_to(p.resolve())
        except (OSError, NotImplementedError):
            shutil.copy(p, subset / p.name)
    return k


def export_official_weights(model_name: str, dest: Path) -> Path:
    """Download official backbone, remap to student/teacher.backbone, save checkpoint."""
    import torch
    dest.parent.mkdir(parents=True, exist_ok=True)
    backbone = torch.hub.load("facebookresearch/dinov2", model_name, pretrained=True)
    sd = backbone.state_dict()
    remapped = {}
    for k, v in sd.items():
        remapped[f"student.backbone.{k}"] = v
        remapped[f"teacher.backbone.{k}"] = v
    torch.save({"model": remapped}, dest)
    return dest


# --------------------------------------------------------------------------- #
# Under torchrun: register dataset + hand off to upstream
# --------------------------------------------------------------------------- #
def run_training(config_file: str, opts: list[str]):
    from eodino import ssl_dataset
    ssl_dataset.register("EODinoTiles")  # teach upstream about our tiles

    sys.path.insert(0, str(ROOT / "external" / "dinov2"))
    from dinov2.train.train import get_args_parser, main  # type: ignore

    argv = ["--config-file", config_file, "--no-resume", *opts]
    args = get_args_parser(add_help=False).parse_args(argv)
    main(args)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tiles", default="data/pca_tiles")
    p.add_argument("--subset", default="data/ssl_subset")
    p.add_argument("--fraction", type=float, default=0.3)
    p.add_argument("--model", default="dinov2_vitl14")
    p.add_argument("--weights", default="checkpoints/dinov2_vitl14_sslinit.pth")
    p.add_argument("--output", default="outputs/ssl_vitl14")
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--config", default=str(CONFIG))
    # internal: set when we are the torchrun child
    p.add_argument("--_run", action="store_true", help=argparse.SUPPRESS)
    return p.parse_known_args()


def main():
    args, extra = parse_args()

    if args._run:
        # We are inside torchrun. `extra` carries the upstream opts overrides.
        run_training(args.config, extra)
        return

    # rank-0 prep
    n = make_subset(Path(args.tiles), Path(args.subset), args.fraction)
    print(f"[prep] SSL subset: {n} tiles -> {args.subset}")
    weights = export_official_weights(args.model, Path(args.weights))
    print(f"[prep] official weights remapped -> {weights}")

    opts = [
        f"train.dataset_path=EODinoTiles:root={args.subset}",
        f"train.output_dir={args.output}",
        f"MODEL.WEIGHTS={weights}",
    ]
    cmd = [
        "torchrun", f"--nproc_per_node={args.gpus}", "--standalone",
        str(Path(__file__).resolve()), "--_run", "--config", args.config, *opts,
    ]
    print("[launch]", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"[done] checkpoints under {args.output}")


if __name__ == "__main__":
    main()
