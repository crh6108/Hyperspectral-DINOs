"""
Optional Track 1 (EC2): DINOv2 SSL pretraining on UNLABELED PCA tiles.

Two modes:

  warm start (default)  Start ViT-L/14 from Meta's official backbone and continue
                        self-supervised learning for a short schedule
                        (configs/ssl_continued_vitl14.yaml).
  --from-scratch        Start from RANDOM weights: Meta's weights are never loaded (nothing
                        is downloaded, no --local-weights needed) and the longer schedule in
                        configs/ssl_scratch_vitl14.yaml is used. Everything the model knows
                        then comes from your tiles alone.

Afterwards, point scripts/infer.py --checkpoint at the produced weights to compare them with
Meta's (or with each other). infer.py treats the two kinds of checkpoint identically.

No labels and no benchmark scenes are used here: SSL reads ``data/pca_tiles`` only, so the
benchmark scenes that infer.py scores later stay completely unseen.

What it does
------------
1. Carve a subset of the PCA tiles into ``data/ssl_subset`` (a fraction of tiles).
2. Warm start only: load Meta's backbone (downloaded, or a local .pth on an air-gapped box)
   and remap it into an SSLMetaArch-shaped checkpoint (student.backbone + teacher.backbone).
   The SSL heads start random either way. From scratch: skip this step; upstream sees an
   empty MODEL.WEIGHTS and initializes every layer itself.
3. Re-exec under ``torchrun`` (upstream reads RANK/WORLD_SIZE from it), register
   the EODinoTiles dataset in-process, and call upstream ``dinov2.train.train.main``.

Usage (single GPU):
  python scripts/pretrain_ssl.py --tiles data/pca_tiles --fraction 0.3 \
      --output outputs/ssl_vitl14 --gpus 1
  python scripts/pretrain_ssl.py --from-scratch --output outputs/ssl_scratch --gpus 1

Heavy step -- run on an EC2 GPU with enough memory for ViT-L SSL (an 8 GB card
will likely OOM; drop train.batch_size_per_gpu or use a larger instance).
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]               # the projects/dinov2 folder
sys.path.insert(0, str(ROOT / "src"))                    # so `import eodino` works
CONFIG = ROOT / "configs" / "ssl_continued_vitl14.yaml"          # warm start: short schedule
SCRATCH_CONFIG = ROOT / "configs" / "ssl_scratch_vitl14.yaml"    # --from-scratch: long schedule


# --------------------------------------------------------------------------- #
# Prep (rank-0, before torchrun)
# --------------------------------------------------------------------------- #
def _link_tiles(paths, subset: Path) -> int:
    """Symlink each tile into ``subset`` (copy it when symlinks aren't allowed, e.g. on Windows)."""
    for p in paths:
        dest = subset / p.name
        try:
            dest.symlink_to(p.resolve())
        except (OSError, NotImplementedError):
            shutil.copy(p, dest)
    return len(paths)


def make_subset(tiles: Path, subset: Path, fraction: float, seed: int = 0) -> int:
    """Rebuild ``subset`` from a random ``fraction`` of the PCA tiles; returns how many."""
    import numpy as np
    from eodino.dataset import find_tiles
    subset.mkdir(parents=True, exist_ok=True)
    for old in find_tiles(subset):                       # start from an empty folder
        old.unlink()
    paths = find_tiles(tiles)
    k = max(1, int(round(fraction * len(paths))))        # how many tiles to keep (at least 1)
    rng = np.random.default_rng(seed)
    return _link_tiles([paths[i] for i in rng.permutation(len(paths))[:k]], subset)


def _remap_backbone_sd(sd: dict, crop_size: int = 224, patch: int = 14) -> dict:
    """Backbone state_dict -> SSLMetaArch-shaped {student,teacher}.backbone.* dict.

    ``pos_embed`` is interpolated to the SSL global-crop grid (crop_size/patch) and
    ``patch_embed.proj`` to the target patch size, so both transfer instead of
    being dropped on the shape mismatch when ``patch`` differs from the official 14.
    """
    from eodino.backbone import interp_patch_embed, interp_pos_embed   # shared with infer.py

    sd = sd.get("model", sd.get("teacher", sd)) if isinstance(sd, dict) else sd
    sd = {k.replace("backbone.", ""): v for k, v in sd.items()}
    new_grid = crop_size // patch                        # patches per side of a global crop
    remapped = {}
    for k, v in sd.items():
        if k == "pos_embed":
            v = interp_pos_embed(v, new_grid * new_grid + 1)     # +1 for the CLS token
        elif k == "patch_embed.proj.weight":
            v = interp_patch_embed(v, patch)
        remapped[f"student.backbone.{k}"] = v            # SSL needs a student copy ...
        remapped[f"teacher.backbone.{k}"] = v            # ... and a teacher copy
    return remapped


def export_official_weights(
        model_name: str, dest: Path, crop_size: int = 224, patch: int = 14) -> Path:
    """Download official backbone, remap to student/teacher.backbone, save checkpoint."""
    import torch
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Downloads Meta's pretrained weights (needs internet; use --local-weights offline).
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
    sd = torch.load(str(src), map_location="cpu")        # load onto the CPU (no GPU needed)
    torch.save({"model": _remap_backbone_sd(sd, crop_size, patch)}, dest)
    return dest


# --------------------------------------------------------------------------- #
# Under torchrun: register dataset + hand off to upstream
# --------------------------------------------------------------------------- #
def run_training(config_file: str, output: str, opts: list[str]):
    from eodino import ssl_dataset
    ssl_dataset.register("EODinoTiles")  # teach upstream about our tiles

    sys.path.insert(0, str(ROOT / "external" / "dinov2"))   # make Meta's training code importable
    from dinov2.train.train import get_args_parser, main  # type: ignore

    # Upstream setup() appends `train.output_dir=abspath(args.output_dir)` to the
    # opts LAST, overriding anything we pass via opts — so the output dir must go
    # through --output-dir, not train.output_dir=...
    argv = ["--config-file", config_file, "--output_dir", output, "--no-resume", *opts]
    args = get_args_parser(add_help=False).parse_args(argv)
    main(args)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tiles", default="data/pca_tiles", help="folder of UNLABELED PCA tiles")
    p.add_argument("--subset", default="data/ssl_subset",
                   help="folder rebuilt on each run with the sampled tiles (links, not copies)")
    p.add_argument("--fraction", type=float, default=0.3, help="share of the tiles to train on")
    p.add_argument("--model", default="dinov2_vitl14")
    p.add_argument("--local-weights", default=None,
                   help="remap this already-downloaded backbone .pth instead of "
                        "fetching from torch.hub (required on the air-gapped EC2)")
    p.add_argument("--from-scratch", action="store_true",
                   help="train from random initialization instead of warm-starting from "
                        "Meta's weights (no download; --local-weights is not allowed). "
                        "Uses configs/ssl_scratch_vitl14.yaml unless --config is given.")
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
    p.add_argument("--config", default=None,
                   help="upstream config yaml (default: ssl_continued_vitl14.yaml, or "
                        "ssl_scratch_vitl14.yaml with --from-scratch)")
    # internal: set when we are the torchrun child
    p.add_argument("--_run", action="store_true", help=argparse.SUPPRESS)
    # parse_known_args: flags we don't define (e.g. train.batch_size_per_gpu=8) are
    # not an error; they come back as `extra` and are forwarded to Meta's training code.
    return p.parse_known_args()


def main():
    args, extra = parse_args()
    args.config = args.config or str(SCRATCH_CONFIG if args.from_scratch else CONFIG)

    if args._run:
        # We are inside torchrun. `extra` carries the upstream opts overrides.
        run_training(args.config, args.output, extra)
        return

    if args.global_crop_size % args.patch_size != 0:         # crops must hold whole patches
        raise SystemExit(
            f"--global-crop-size {args.global_crop_size} must be divisible by "
            f"--patch-size {args.patch_size}")
    if args.from_scratch and args.local_weights:             # contradictory: fail before any slow step
        raise SystemExit("--from-scratch trains from random weights; drop --local-weights "
                         "(or drop --from-scratch to warm-start from them)")

    # rank-0 prep (runs once, before torchrun starts the training processes)
    n_tiles = make_subset(Path(args.tiles), Path(args.subset), args.fraction)
    print(f"[prep] SSL subset: {n_tiles} unlabeled PCA tiles -> {args.subset}")
    weights_opts = []                                        # from scratch: no MODEL.WEIGHTS at all
    if args.from_scratch:
        # Leaving MODEL.WEIGHTS at the config's '' makes upstream's checkpointer log "No
        # checkpoint found. Initializing model from scratch" -- every layer keeps the random
        # init the ViT constructor gave it. (--no-resume is always passed, so a stale
        # checkpoint left in --output can't be picked up either.)
        print("[prep] --from-scratch: random initialization, Meta's weights are NOT loaded")
    elif args.local_weights:                                 # offline: use the staged file
        weights = remap_local_weights(
            Path(args.local_weights), Path(args.weights),
            args.global_crop_size, args.patch_size)
        print(f"[prep] local weights remapped -> {weights}")
        weights_opts = [f"MODEL.WEIGHTS={weights}"]
    else:
        weights = export_official_weights(
            args.model, Path(args.weights), args.global_crop_size, args.patch_size)
        print(f"[prep] official weights remapped -> {weights}")
        weights_opts = [f"MODEL.WEIGHTS={weights}"]

    # NB: output_dir is passed via --output-dir (see run_training), not opts.
    # student.patch_size goes through opts so the arch matches the remapped weights;
    # an explicit student.patch_size=... in `extra` still wins (appended last).
    opts = [
        f"train.dataset_path=EODinoTiles:root={args.subset}",
        *weights_opts,
        f"student.patch_size={args.patch_size}",
        *extra,  # forward raw upstream overrides, e.g. train.batch_size_per_gpu=8
    ]
    # Re-run THIS file under torchrun (which sets up the GPU workers); "--_run" tells the
    # child process to skip the prep above and go straight to training.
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
