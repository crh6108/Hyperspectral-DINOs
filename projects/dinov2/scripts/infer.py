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

from eodino import aws, backbone, dataset, feature_pca, metrics  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/pca_tiles", help="local PCA-tile dir")
    p.add_argument("--s3-prefix", default=None, help="ARL prefix to sync if --data empty")
    p.add_argument("--model", default="dinov2_vitl14")
    p.add_argument("--source", choices=["hub", "local"], default="hub")
    p.add_argument("--checkpoint", default=None, help="local SSL weights (Variant 2)")
    p.add_argument("--patch-size", type=int, default=14, choices=[1, 2, 7, 14],
                   help="ViT patch-embedding size. Only 14 has official pretrained "
                        "weights; other sizes need a matching local --checkpoint "
                        "(--source local). --image-size must be divisible by this.")
    p.add_argument("--image-size", type=int, default=518,
                   help="divisible by --patch-size")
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
    p.add_argument("--labels", default=None,
                   help="GT label raster(s) -> writes <out>/metrics.png + metrics.json. "
                        "A local file (one whole-scene GT), a local dir (files named "
                        "<tile-name>.<ext>), or an s3:// file/prefix. 0 = unlabeled.")
    p.add_argument("--label-key", default=None,
                   help="variable name inside a .mat/.npz label file (auto if unambiguous)")
    p.add_argument("--k-folds", type=int, default=0,
                   help="k-fold CV of a supervised LogisticRegression linear probe on "
                        "the labeled patches (needs --labels); writes <out>/cv_metrics.png "
                        "+ cv_metrics.json. 0 = off (default).")
    p.add_argument("--cv-seed", type=int, default=0,
                   help="shuffle seed for the k-fold tile split")
    return p.parse_args()


def resolve_labels(spec: str) -> Path:
    """Local path for ``--labels``, syncing from S3 first when given an s3:// URI."""
    if not spec.startswith("s3://"):
        return Path(spec)
    dest = Path("data/hs_labels")
    if spec.endswith("/"):
        return aws.sync_prefix(spec, dest)        # needs s3:ListBucket
    return aws.download(spec, dest / Path(spec).name)


def main():
    args = parse_args()
    if args.road_cluster is not None and not (0 <= args.road_cluster < args.kmeans_k):
        raise SystemExit(
            f"--road-cluster must be in [0, {args.kmeans_k - 1}] for k={args.kmeans_k}")
    if args.image_size % args.patch_size != 0:
        raise SystemExit(
            f"--image-size {args.image_size} must be divisible by "
            f"--patch-size {args.patch_size}")
    ds = dataset.PCATileDataset(
        args.data, s3_prefix=args.s3_prefix, image_size=args.image_size
    )
    model = backbone.load_backbone(
        args.model, pretrained=args.source == "hub",
        source=args.source, checkpoint=args.checkpoint, patch_size=args.patch_size,
    )
    gh, gw = backbone.grid_shape((args.image_size, args.image_size), patch=args.patch_size)
    out_dir = Path(args.out)
    n = len(ds) if args.limit <= 0 else min(args.limit, len(ds))
    print(f"Running {args.model} over {n} tiles -> {out_dir}")

    if args.k_folds and not args.labels:
        raise SystemExit("--k-folds needs --labels (the probe trains on the GT rasters)")
    acc, gt_files, gt_cache = None, {}, {}
    cv_tiles = [] if args.k_folds else None
    if args.labels:
        gt_files = metrics.find_label_files(resolve_labels(args.labels))
        if not gt_files:
            raise SystemExit(f"no label files found for --labels {args.labels}")
        gt_cache = {k: metrics.load_labels(f, args.label_key) for k, f in gt_files.items()}
        class_ids = sorted({int(c) for g in gt_cache.values() for c in np.unique(g) if c > 0})
        if len(class_ids) < 2:
            raise SystemExit(f"need >= 2 labeled classes, found {class_ids}")
        acc = metrics.MetricsAccumulator(class_ids)
        print(f"Metrics on: {len(class_ids)} classes {class_ids}, KMeans k={len(class_ids)}")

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

        if acc is not None:
            hw = image.shape[:2]
            valid = image.max(axis=-1) > args.bg_threshold               # real-data pixels
            recon = feature_pca.to_overlay(comps, (gh, gw), image, alpha=1.0, fg=fg)
            acc.add_reconstruction(recon, image, valid)
            gt = gt_cache.get(meta["name"], gt_cache.get("*"))
            if gt is None:
                print(f"  [warn] no label file for tile {meta['name']}; skipped in accuracy")
            else:
                clusters = feature_pca.cluster_labels(tokens, (gh, gw), k=acc.k, fg=fg)
                acc.add_classification(metrics.resize_nearest(clusters, hw),
                                       metrics.resize_nearest(gt, hw), valid)
                if cv_tiles is not None:
                    X, y = metrics.patch_pixel_samples(tokens, gt, (gh, gw), fg, class_ids)
                    if len(y):
                        cv_tiles.append((X, y))
        if (i + 1) % 10 == 0 or i + 1 == n:
            print(f"  {i + 1}/{n}")

    print(f"Done. Panels in {out_dir}")
    if acc is not None:
        s = acc.summary()
        title = f"{args.model} ({args.source}" + (f": {args.checkpoint}" if args.checkpoint else "") + ")"
        report = metrics.save_report(s, out_dir, title=title)
        print(f"OA {s['overall_accuracy']:.4f} | AA {s['average_accuracy']:.4f} | "
              f"MSE {s['mse']:.5f} (aligned {s['mse_aligned']:.5f}) -> {report}")

    if cv_tiles is not None:
        title = f"{args.model} ({args.source}" + (f": {args.checkpoint}" if args.checkpoint else "") + ")"
        try:
            # Patches are pooled across tiles; folds clamp to the rarest class count
            # inside kfold_linear_probe, so cv["n_folds"] reports what actually ran.
            cv = metrics.kfold_linear_probe(cv_tiles, class_ids, args.k_folds, args.cv_seed)
        except ValueError as e:
            print(f"  [warn] linear probe skipped: {e}")
        else:
            cv_report = metrics.save_cv_report(
                cv, out_dir, title=f"Linear-probe {cv['n_folds']}-fold CV — {title}")
            print(f"CV OA {cv['overall_accuracy']:.4f} ± {cv['oa_std']:.4f} | "
                  f"AA {cv['average_accuracy']:.4f} ± {cv['aa_std']:.4f} "
                  f"({cv['n_folds']} folds over {cv['n_tiles']} tiles, "
                  f"{cv['n_labeled_pixels']:,} labeled px) -> {cv_report}")


if __name__ == "__main__":
    main()
