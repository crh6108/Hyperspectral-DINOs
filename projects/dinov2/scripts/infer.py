"""
Inference + qualitative road/not-road panels (both variants).

Runs one DINOv2 backbone over the PCA-tile dataset and writes, per tile, a
side-by-side panel: [input | feature-PCA overlay | road mask].

Variant 1 (off-the-shelf):
  conda run -n dinov2 python scripts/infer.py \
      --data data/pca_tiles --model dinov2_vitl14 --source hub \
      --out outputs/offtheshelf

Variant 2 (continued-SSL weights):
  conda run -n dinov2 python scripts/infer.py \
      --data data/pca_tiles --model dinov2_vitl14 --source local \
      --checkpoint checkpoints/ssl_vitl14/last.pth \
      --out outputs/ssl

Point --data at a local tile dir, or pass --s3-prefix to sync from ARL first.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eodino import backbone, dataset, feature_pca  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/pca_tiles", help="local PCA-tile dir")
    p.add_argument("--s3-prefix", default=None, help="ARL prefix to sync if --data empty")
    p.add_argument("--model", default="dinov2_vitl14")
    p.add_argument("--source", choices=["hub", "local"], default="hub")
    p.add_argument("--checkpoint", default=None, help="local SSL weights (Variant 2)")
    p.add_argument("--image-size", type=int, default=518, help="divisible by 14")
    p.add_argument("--out", default="outputs/infer")
    p.add_argument("--limit", type=int, default=0, help="cap tiles (0 = all)")
    p.add_argument("--kmeans-k", type=int, default=2,
                   help="number of KMeans clusters over patch embeddings")
    p.add_argument("--bg-threshold", type=int, default=0,
                   help="patches whose pixels are all <= this are background "
                        "(the AVIRIS all-zero borders) and are ignored")
    p.add_argument("--road-cluster", type=int, default=None,
                   help="force which cluster (0..k-1) is 'road' -> binary mask. "
                        "Default: k=2 uses the minority cluster; k>2 shows all "
                        "clusters colorized so you can pick the road index.")
    return p.parse_args()


def main():
    args = parse_args()
    if args.road_cluster is not None and not (0 <= args.road_cluster < args.kmeans_k):
        raise SystemExit(
            f"--road-cluster must be in [0, {args.kmeans_k - 1}] for k={args.kmeans_k}")
    ds = dataset.PCATileDataset(
        args.data, s3_prefix=args.s3_prefix, image_size=args.image_size
    )
    model = backbone.load_backbone(
        args.model, pretrained=args.source == "hub",
        source=args.source, checkpoint=args.checkpoint,
    )
    gh, gw = backbone.grid_shape((args.image_size, args.image_size))
    out_dir = Path(args.out)
    n = len(ds) if args.limit <= 0 else min(args.limit, len(ds))
    print(f"Running {args.model} over {n} tiles -> {out_dir}")

    for i in range(n):
        tensor, meta = ds[i]
        tokens = backbone.patch_features(model, tensor.unsqueeze(0))[0]  # (Np, C)
        image = dataset.load_tile(meta["path"])                          # (H,W,3) uint8
        fg = feature_pca.foreground_patch_mask(image, (gh, gw), thresh=args.bg_threshold)
        comps = feature_pca.feature_pca(tokens, n=3, fg=fg)
        overlay = feature_pca.to_overlay(comps, (gh, gw), image, fg=fg)
        if args.road_cluster is None and args.kmeans_k > 2:
            mask = feature_pca.cluster_colormap(tokens, (gh, gw), k=args.kmeans_k, fg=fg)
        else:
            mask = feature_pca.road_mask(tokens, (gh, gw), road_cluster=args.road_cluster,
                                         k=args.kmeans_k, fg=fg)
        feature_pca.save_panel(image, overlay, mask, out_dir / f"{meta['name']}.png")
        if (i + 1) % 10 == 0 or i + 1 == n:
            print(f"  {i + 1}/{n}")

    print(f"Done. Panels in {out_dir}")


if __name__ == "__main__":
    main()
