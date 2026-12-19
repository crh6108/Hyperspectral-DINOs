"""
Run a frozen DINOv2 over each image, draw picture panels, and (with --labels) score it.

Per image it writes a side-by-side panel: [input | feature-PCA overlay | KMeans mask].

With --labels it also measures how well the embeddings separate the ground-truth classes:
  1. every image is cropped to a whole number of patches (see eodino.tiling) and sent
     through DINOv2 ONCE at its real size -- each patch gets one embedding vector;
  2. the patches are randomly split into TRAIN and TEST (--split), or into CV folds;
  3. a small head (--head mlp | logreg | kmeans) is fitted on the labeled TRAIN patches
     and scored on the labeled TEST patches. The DINOv2 weights are never changed.
Results: <out>/metrics.json, <out>/metrics.png and <out>/split.json. With --head road it also
writes <out>/loss.png: the decoder's training loss per step, all CV folds on one plot.

Meta's official weights (downloads them; needs internet):
  python scripts/infer.py --data data/hs_bench/Salinas/tiles \
      --labels data/hs_bench/Salinas/labels --out outputs/salinas

Your own / staged weights (air-gapped machine, or continued-SSL output):
  python scripts/infer.py --data data/hs_bench/Salinas/tiles \
      --labels data/hs_bench/Salinas/labels \
      --checkpoint checkpoints/dinov2_vitl14_pretrain.pth --out outputs/salinas

Local or cloud: --data and --labels can be folders on disk, or --labels can be an s3://
path (downloaded first). Pass --s3-prefix to fill an EMPTY --data folder from S3.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Make `import eodino` work when this file is run directly (the package lives in ../src).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eodino import aws, backbone, dataset, feature_pca, metrics, roads, tiling  # noqa: E402

# Name = [weights]_[train]_[head]_[patch]_[split]_[num]
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # --- inputs ---------------------------------------------------------------
    p.add_argument("--data", default="data/pca_tiles", help="folder of images (PCA tiles)")
    p.add_argument("--s3-prefix", default=None, help="S3 prefix to download into --data if it is empty")
    p.add_argument("--labels", default=None,
                   help="ground-truth rasters: a file (one whole scene), a folder (files named "
                        "<image-name>.<ext>), or an s3:// file/prefix. 0 = unlabeled. "
                        "Turns scoring on.")
    p.add_argument("--label-key", default=None,
                   help="variable name inside a .mat/.npz label file (auto if unambiguous)")
    p.add_argument("--limit", type=int, default=0, help="only use the first N images (0 = all)")
    # --- model ----------------------------------------------------------------
    p.add_argument("--model", default="dinov2_vitl14", help="DINOv2 architecture name")
    p.add_argument("--checkpoint", default=None,
                   help="local weights file. Leave out to download Meta's official weights.")
    p.add_argument("--random-init", action="store_true",
                   help="use the backbone's RANDOM initial weights (untrained control): nothing is "
                        "downloaded or loaded. Cannot be combined with --checkpoint. Seeded by --seed.")
    p.add_argument("--patch-size", type=int, default=14, choices=[1, 2, 7, 14],
                   help="ViT patch size (the 'tile' size in pixels). Only 14 has official "
                        "weights; other sizes need a matching --checkpoint.")
    # --- scoring (used with --labels) -----------------------------------------
    p.add_argument("--head", choices=list(metrics.HEADS), default="mlp",
                   help="what is trained on the train patches: 'mlp' (small neural net, "
                        "default), 'logreg' (logistic regression), 'kmeans' "
                        "(clusters named by the train labels), or 'road': an upsampling "
                        "segmentation decoder that turns the patch embeddings into per-PIXEL "
                        "features, fuses each pixel's spectral values with them, and classifies "
                        "with an MLP whose one hidden layer has 2 units (road vs not-road, scored "
                        "per pixel; ignores --mlp-hidden)")
    p.add_argument("--mlp-hidden", default="512,128",
                   help="hidden-layer widths for --head mlp, comma-separated")
    p.add_argument("--split", nargs=3, type=float, default=[70, 30, 1],
                   metavar=("TRAIN", "TEST", "CV"),
                   help="TRAIN and TEST are the ratio of patches (70 30 = 70%% / 30%%); "
                        "CV = 1 runs cross-validation (k = round(1/test share) folds, e.g. "
                        "70:30 -> 3 folds), CV = 0 does one plain split. Default: 70 30 1")
    p.add_argument("--seed", type=int, default=0, help="seed for the random split (and MLP/KMeans)")
    # --- picture panels ---------------------------------------------------------
    p.add_argument("--kmeans-k", type=int, default=0,
                   help="clusters in the panel mask. 0 (default) = the number of GT classes "
                        "when --labels is given, otherwise 2")
    p.add_argument("--bg-threshold", type=int, default=0,
                   help="pixels at or below this value are background (the all-zero borders)")
    p.add_argument("--road-cluster", type=int, default=None,
                   help="force which cluster (0..k-1) is 'road' -> binary mask. Default: k=2 "
                        "uses the smaller cluster; k>2 colours every cluster.")
    p.add_argument("--road-class", type=int, default=None,
                   help="GT class id of the road class. With --head road this is required: the "
                        "predicted road pixels are saved as a binary mask (road_pred.png) next "
                        "to the ground-truth one (road_gt.png) and a comparison (road_compare.png)")
    p.add_argument("--decoder-steps", type=int, default=300,
                   help="--head road: optimizer steps of the upsampling decoder, per fold")
    p.add_argument("--decoder-width", type=int, default=64,
                   help="--head road: channels of the decoder's first layer (later stages halve it)")
    p.add_argument("--out", default="outputs/infer", help="output folder")
    return p.parse_args()


def parse_hidden(text: str) -> tuple[int, ...]:
    """'512,128' -> (512, 128); stops early with a clear message on a typo."""
    try:
        hidden = tuple(int(h) for h in text.split(",") if h.strip())
    except ValueError:
        raise SystemExit(f"--mlp-hidden must be comma-separated integers, got {text!r}")
    if not hidden or min(hidden) < 1:
        raise SystemExit(f"--mlp-hidden needs at least one positive width, got {text!r}")
    return hidden


def load_prepared_tiling(data_dir: str):
    """The ``tiling.json`` written by prepare_hs_benchmarks.py (one folder above ``tiles/``), if any."""
    f = Path(data_dir).parent / "tiling.json"
    return json.loads(f.read_text()) if f.is_file() else None


def embed(model, tensor):
    """One image -> its ``(n_patches, C)`` patch embeddings (a whole scene in one pass)."""
    import torch
    try:
        return backbone.patch_features(model, tensor.unsqueeze(0))[0]
    except torch.cuda.OutOfMemoryError:
        raise SystemExit(
            f"GPU ran out of memory embedding a {tuple(tensor.shape[-2:])} image in one pass "
            "(self-attention memory grows with the square of the patch count). Free the GPU, "
            "use a smaller image / larger --patch-size, or run on a bigger GPU.")


def main():
    args = parse_args()

    # ---- check the options BEFORE loading anything slow --------------------------
    train_w, test_w, cv = args.split
    if min(train_w, test_w) <= 0 or cv not in (0, 1):
        raise SystemExit(f"--split must be 'TRAIN TEST CV' with positive ratios and CV 0 or 1, "
                         f"got {args.split}")
    cv = int(cv)
    hidden = parse_hidden(args.mlp_hidden)
    if args.head == "road" and (args.road_class is None or not args.labels):
        raise SystemExit("--head road needs --labels and --road-class <GT class id of the road class>")
    if args.random_init and args.checkpoint:
        raise SystemExit("--random-init uses untrained weights, so it cannot be combined with --checkpoint")
    if args.decoder_steps < 1 or args.decoder_width < 4:
        raise SystemExit("--decoder-steps must be >= 1 and --decoder-width >= 4")

    ds = dataset.PCATileDataset(args.data, patch_size=args.patch_size, s3_prefix=args.s3_prefix)
    n = len(ds) if args.limit <= 0 else min(args.limit, len(ds))
    if args.head == "road" and n != 1:
        raise SystemExit(f"--head road works on one scene at a time; --data holds {n} image(s) "
                         "(give it a single scene, or use --limit 1)")

    # ---- ground truth (optional) ------------------------------------------------
    gt_cache, class_ids = {}, []
    if args.labels:
        gt_files = metrics.find_label_files(aws.resolve_labels(args.labels))
        if not gt_files:
            raise SystemExit(f"no label files found for --labels {args.labels}")
        gt_cache = {key: metrics.load_labels(f, args.label_key) for key, f in gt_files.items()}
        class_ids = sorted({int(c) for g in gt_cache.values() for c in np.unique(g) if c > 0})
        if len(class_ids) < 2:
            raise SystemExit(f"need >= 2 labeled classes, found {class_ids}")
        if args.head == "road" and args.road_class not in class_ids:
            raise SystemExit(f"--road-class {args.road_class} is not a labeled class in the GT {class_ids}")
    k = args.kmeans_k or (len(class_ids) if class_ids else 2)   # panel clusters: default = #classes
    if args.road_cluster is not None and not (0 <= args.road_cluster < k):
        raise SystemExit(f"--road-cluster must be in [0, {k - 1}] for k={k}")

    # ---- model --------------------------------------------------------------------
    if args.random_init:
        import torch
        torch.manual_seed(args.seed)                  # repeatable random initial weights
        model = backbone.load_backbone(args.model, patch_size=args.patch_size, random_init=True)
        weights = "random init (untrained)"
    else:
        model = backbone.load_backbone(args.model, checkpoint=args.checkpoint, patch_size=args.patch_size)
        weights = args.checkpoint or "Meta official weights"
    out_dir = Path(args.out)
    print(f"Running {args.model} ({weights}) over {n} image(s) -> {out_dir}")
    if class_ids:
        print(f"Scoring: {len(class_ids)} classes {class_ids}; head={args.head}; "
              f"split {train_w:g}:{test_w:g} {'CV' if cv else 'single split'}")

    # ---- per-image loop ------------------------------------------------------------
    mse = metrics.MseAccumulator()                 # picture-reconstruction error
    crops, Xs, ys, purities, names = [], [], [], [], []   # collected over the labeled images
    gts_cropped, images = [], []                   # each labeled image's cropped GT raster / cropped picture
    labeled_px_removed = 0                         # labeled pixels lost to border cropping
    for i in range(n):
        tensor, meta = ds[i]                       # tensor for the model; meta carries the image
        image, crop = meta["image"], meta["crop"]  # the cropped uint8 picture, and how it was cropped
        gh, gw = crop.grid                         # patch grid: rows x columns
        tokens = embed(model, tensor)              # (gh*gw, C): one vector per patch
        assert tokens.shape[0] == gh * gw, f"{tokens.shape[0]} tokens for a {gh}x{gw} grid"

        # Picture panel: [input | feature-PCA overlay | KMeans mask]
        fg = feature_pca.foreground_patch_mask(image, (gh, gw), thresh=args.bg_threshold)
        comps = feature_pca.feature_pca(tokens, n=3, fg=fg)
        overlay = feature_pca.to_overlay(comps, (gh, gw), image, fg=fg)
        if args.road_cluster is None and k > 2:
            mask = feature_pca.cluster_colormap(tokens, (gh, gw), k=k, fg=fg)
        else:
            mask = feature_pca.road_mask(tokens, (gh, gw), road_cluster=args.road_cluster, k=k, fg=fg)
        feature_pca.save_panel(image, overlay, mask, out_dir / f"{meta['name']}.png")

        if args.labels:
            valid = image.max(axis=-1) > args.bg_threshold               # pixels with real data
            recon = feature_pca.to_overlay(comps, (gh, gw), image, alpha=1.0, fg=fg)
            mse.add_reconstruction(recon, image, valid)

            gt = gt_cache.get(meta["name"], gt_cache.get("*"))           # this image's label raster
            if gt is None:
                print(f"  [warn] no label file for {meta['name']}; not scored")
            else:
                if gt.shape != (crop.h, crop.w):
                    raise SystemExit(f"{meta['name']}: label raster {gt.shape} does not match the "
                                     f"image {(crop.h, crop.w)}; they must cover the same area")
                gt_c = crop.apply(gt)                                    # same crop as the image
                labeled_px_removed += int((gt > 0).sum() - (gt_c > 0).sum())
                labels, purity = tiling.patch_labels(gt_c, args.patch_size, class_ids)
                crops.append(crop)
                names.append(meta["name"])
                gts_cropped.append(gt_c)
                images.append(image)
                Xs.append(tokens.cpu().numpy().astype(np.float32))
                ys.append(labels)
                purities.append(purity)
        if (i + 1) % 10 == 0 or i + 1 == n:
            print(f"  {i + 1}/{n}")

    print(f"Done. Panels in {out_dir}")
    if not args.labels:
        return
    if not Xs:
        raise SystemExit("none of the images had a label file; nothing to score")

    # ---- split the patches, fit the head, score it ---------------------------------
    X, y, purity = np.concatenate(Xs), np.concatenate(ys), np.concatenate(purities)
    pred_tiles = np.full(len(y), -1, dtype=np.int64)           # predicted class per scored patch
    road_px = None                                             # --head road: (pred_px, scored_px) rasters
    try:
        folds = tiling.make_folds(len(y), train_w, test_w, cv, args.seed)
        if args.head == "road":
            # Upsampling decoder: patch embeddings + the pixels' own spectral values -> a road
            # decision per PIXEL (scored per pixel; the patch split above decides train vs test).
            from eodino import road_decoder
            cfg = road_decoder.DecoderConfig(width=args.decoder_width, steps=args.decoder_steps,
                                             seed=args.seed)
            summary, pred_px, scored_px = road_decoder.evaluate_road(
                X, images[0], gts_cropped[0], crops[0].grid, args.patch_size, args.road_class,
                folds, cfg)
            road_px = (pred_px, scored_px)
        else:
            summary = metrics.evaluate_folds(X, y, folds, class_ids, args.head, hidden, args.seed,
                                             pred_out=pred_tiles)
    except ValueError as e:
        raise SystemExit(f"scoring failed: {e}")

    # Pixels removed by cropping: whatever prepare_hs_benchmarks already removed + what we removed now.
    prepared = load_prepared_tiling(args.data) if len(crops) == 1 else None
    info = tiling.summarize_crops(crops, prepared)
    info["labeled_removed_px"] = labeled_px_removed + (prepared or {}).get("labeled_removed_px", 0)

    labeled = y >= 0
    summary.update(mse.summary())
    summary.update({
        "model": args.model,
        "weights": weights,
        "patch_size": args.patch_size,
        "split": {"train": train_w, "test": test_w, "cv": cv, "seed": args.seed},
        "patches_total": int(len(y)),
        "patches_labeled": int(labeled.sum()),
        "label_purity_mean": float(purity[labeled].mean()),
        "tiling": info,
    })
    title = (f"{args.head} head, " + (f"{summary['n_folds']}-fold CV" if cv else "single split")
             + f" -- {args.model} ({weights})")
    report = metrics.save_report(summary, out_dir, title=title)
    # split.json: enough to rebuild every fold (train = every patch not in that fold's test list)
    (out_dir / "split.json").write_text(json.dumps({
        "seed": args.seed, "ratio": [train_w, test_w], "cv": cv, "n_patches": int(len(y)),
        "grid": list(crops[0].grid) if len(crops) == 1 else None,
        "test_indices": [te.tolist() for _, te in folds],
    }))

    if args.head == "road":
        pred_px, scored_px = road_px
        masks = roads.pixel_road_masks(pred_px, scored_px, gts_cropped[0], args.road_class)
        roads.save_road_masks(masks, out_dir, args.road_class)
        summary["road_class"] = args.road_class
        (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
        print(f"Road masks (class {args.road_class}) -> {out_dir}/road_pred.png, road_gt.png, road_compare.png")
        # The decoder's training loss, every CV fold on one plot (the curves are also in metrics.json).
        loss_png = metrics.save_loss_plot(
            summary["per_fold"], out_dir / "loss.png",
            title=f"{names[0]} -- road decoder training loss ({summary['n_folds']}-fold CV)" if cv
            else f"{names[0]} -- road decoder training loss (single split)")
        if loss_png:
            print(f"Training-loss plot -> {loss_png}")

    unit = "pixels" if summary.get("metric_unit") == "pixel" else "tiles"
    spread = lambda m, s: f"{m:.4f}" if s is None else f"{m:.4f} ± {s:.4f}"   # noqa: E731
    print(f"OA {spread(summary['overall_accuracy'], summary['oa_std'])} | "
          f"AA {spread(summary['average_accuracy'], summary['aa_std'])} | "
          f"P {spread(summary['precision'], summary['precision_std'])} | "
          f"R {spread(summary['recall'], summary['recall_std'])} | "
          f"F1 {spread(summary['f1'], summary['f1_std'])} | "
          f"{summary['n_folds_scored']}/{summary['n_folds']} fold(s) | "
          f"{summary['n_scored_px' if unit == 'pixels' else 'n_scored_tiles']:,} test {unit} | "
          f"{info['removed_px']:,} px cropped ({info['removed_pct']:.1f}%) -> {report}")


if __name__ == "__main__":
    main()
