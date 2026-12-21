"""
Road detection with a frozen DINOv2, scored LEAVE-ONE-SCENE-OUT over the 13 road benchmarks.

  1. every scene under --data is cropped to a whole number of patches (see eodino.tiling) and sent
     through DINOv2 ONCE at its real size -- each patch gets one embedding vector. The DINOv2 weights
     are never changed;
  2. for each scene in turn (one FOLD per scene), a fresh road decoder (eodino.road_decoder: patch
     embeddings upsampled to pixels, fused with the pixels' own spectral values, classified by an
     MLP with a 2-unit hidden layer) is trained on the labeled pixels of the OTHER scenes, on whole
     scenes at a time (one optimizer step per scene, no cropping);
  3. that decoder labels every pixel of the validation scene, scored road vs labeled-not-road.

Per scene it writes <out>/<Scene>/: the picture panel, metrics.json / metrics.png, and the road masks
(road_pred.png, road_gt.png, road_compare.png) and that fold's training loss twice, as loss_curve_true.png
(every step) and loss_curve_running.png (trailing mean). Once per run it writes, in <out>/: loss.png (every
fold on one plot), and loss_average_true.png / loss_average_running.png (the average over folds of the true
loss, and of the running means), and val_loss.png: the same plot for the VALIDATION loss, i.e. the validation
scene's loss, scored every --val-every (default 4) optimizer steps. The curves are also stored in each metrics.json.

Meta's official weights (downloads them; needs internet):
  python scripts/infer.py --data data/hs_bench_road --out outputs/road_loso

Your own / staged weights (air-gapped machine, or SSL output):
  python scripts/infer.py --data data/hs_bench_road \
      --checkpoint checkpoints/dinov2_vitl14_pretrain.pth --out outputs/road_loso

--data is the folder written by scripts/prepare_hs_benchmarks.py: <Scene>/tiles/<Scene>.png,
<Scene>/labels/<Scene>.npy. The road class id of each scene comes from the subset file
(configs/HS-SingleScene-RoadDet.txt). --only runs a subset of the scenes (they are then the whole
leave-one-out pool).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Make `import eodino` work when this file is run directly (the package lives in ../src).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eodino import backbone, dataset, feature_pca, metrics, road_decoder, roads, tiling  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # --- inputs ---------------------------------------------------------------
    p.add_argument("--data", default="data/hs_bench_road",
                   help="folder of prepared scenes: <Scene>/tiles/<Scene>.png + <Scene>/labels/<Scene>.npy")
    p.add_argument("--subset", default=str(roads.SUBSET_FILE),
                   help="the 'Scene (road class id)' list; only these scenes are used")
    p.add_argument("--only", nargs="+", default=None, metavar="SCENE",
                   help="run only these scenes (names as in --subset). They form the whole leave-one-out "
                        "pool, so give at least two")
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
    # --- the road decoder -------------------------------------------------------
    p.add_argument("--decoder-epochs", type=int, default=25,
                   help="passes over the train scenes, per fold. The decoder trains on WHOLE scenes: one "
                        "optimizer step per scene, so a fold of 12 train scenes takes 12 steps per epoch")
    p.add_argument("--val-every", type=int, default=4,
                   help="score the validation scene's loss every N optimizer steps and "
                        "draw it in val_loss.png; 0 turns it off. Watched only: it never changes training")
    p.add_argument("--decoder-width", type=int, default=64,
                   help="channels of the decoder's first layer (later stages halve it)")
    p.add_argument("--seed", type=int, default=0, help="seed for the decoder (and the random init)")
    # --- picture panels ---------------------------------------------------------
    p.add_argument("--kmeans-k", type=int, default=2, help="clusters in the panel's KMeans mask")
    p.add_argument("--bg-threshold", type=int, default=0,
                   help="pixels at or below this value are background (the all-zero borders)")
    p.add_argument("--road-cluster", type=int, default=None,
                   help="force which cluster (0..k-1) is 'road' in the panel mask")
    p.add_argument("--out", default="outputs/infer", help="output folder")
    return p.parse_args()


def find_scenes(data: Path, subset: dict[str, int], only: list[str] | None) -> dict[str, int]:
    """``{scene: road class}`` for the scenes of ``subset`` that exist under ``data`` (and ``only``)."""
    if only:
        wanted = {roads.canonical(n) for n in only}
        unknown = sorted(wanted - set(subset))
        if unknown:
            raise SystemExit(f"--only: {unknown} are not in the subset file; choose from {sorted(subset)}")
        subset = {k: v for k, v in subset.items() if k in wanted}
    have = {k: v for k, v in subset.items() if (data / k / "tiles" / f"{k}.png").is_file()
            and (data / k / "labels" / f"{k}.npy").is_file()}
    missing = sorted(set(subset) - set(have))
    if missing:
        print(f"  [warn] not prepared under {data}, left out of the run: {missing}")
    if len(have) < 2:
        raise SystemExit(f"leave-one-scene-out needs at least 2 prepared scenes under {data}, found "
                         f"{sorted(have)} (run scripts/prepare_hs_benchmarks.py first)")
    return have


def embed(model, tensor):
    """One image -> its ``(n_patches, C)`` patch embeddings (a whole scene in one pass)."""
    import torch
    try:
        return backbone.patch_features(model, tensor.unsqueeze(0))[0]
    except torch.cuda.OutOfMemoryError:
        raise SystemExit(
            f"GPU ran out of memory embedding a {tuple(tensor.shape[-2:])} image in one pass "
            "(self-attention memory grows with the square of the patch count). Free the GPU, "
            "use a larger --patch-size, or run on a bigger GPU.")


def load_prepared_tiling(scene_dir: Path):
    """The ``tiling.json`` written by prepare_hs_benchmarks.py for this scene, if any."""
    f = scene_dir / "tiling.json"
    return json.loads(f.read_text()) if f.is_file() else None


def main():
    args = parse_args()

    # ---- check the options BEFORE loading anything slow --------------------------
    if args.random_init and args.checkpoint:
        raise SystemExit("--random-init uses untrained weights, so it cannot be combined with --checkpoint")
    if args.decoder_epochs < 1 or args.decoder_width < 4:
        raise SystemExit("--decoder-epochs must be >= 1 and --decoder-width >= 4")
    if args.val_every < 0:
        raise SystemExit("--val-every must be >= 0 (0 = no validation loss)")
    data, out_dir = Path(args.data), Path(args.out)
    scenes = find_scenes(data, roads.load_subset(args.subset), args.only)

    # ---- model --------------------------------------------------------------------
    if args.random_init:
        import torch
        torch.manual_seed(args.seed)                  # repeatable random initial weights
        model = backbone.load_backbone(args.model, patch_size=args.patch_size, random_init=True)
        weights = "random init (untrained)"
    else:
        model = backbone.load_backbone(args.model, checkpoint=args.checkpoint, patch_size=args.patch_size)
        weights = args.checkpoint or "Meta official weights"
    print(f"Running {args.model} ({weights}) over {len(scenes)} scene(s) -> {out_dir}")

    # ---- 1. embed every scene once, write its picture panel -------------------------
    sd_list, crops, mses = [], {}, {}
    for i, (name, road_class) in enumerate(scenes.items(), start=1):
        ds = dataset.PCATileDataset(data / name / "tiles", patch_size=args.patch_size, s3_prefix=False)
        tensor, meta = ds[0]
        image, crop = meta["image"], meta["crop"]       # the cropped uint8 picture, and how it was cropped
        gh, gw = crop.grid
        tokens = embed(model, tensor)                    # (gh*gw, C): one vector per patch
        assert tokens.shape[0] == gh * gw, f"{tokens.shape[0]} tokens for a {gh}x{gw} grid"

        # Picture panel: [input | feature-PCA overlay | KMeans mask]
        fg = feature_pca.foreground_patch_mask(image, (gh, gw), thresh=args.bg_threshold)
        comps = feature_pca.feature_pca(tokens, n=3, fg=fg)
        overlay = feature_pca.to_overlay(comps, (gh, gw), image, fg=fg)
        mask = feature_pca.road_mask(tokens, (gh, gw), road_cluster=args.road_cluster, k=args.kmeans_k, fg=fg)
        feature_pca.save_panel(image, overlay, mask, out_dir / name / f"{name}.png")
        mse = metrics.MseAccumulator()
        mse.add_reconstruction(feature_pca.to_overlay(comps, (gh, gw), image, alpha=1.0, fg=fg), image,
                               image.max(axis=-1) > args.bg_threshold)
        mses[name] = mse.summary()

        gt_raw = metrics.load_labels(data / name / "labels" / f"{name}.npy")
        if gt_raw.shape != (crop.h, crop.w):
            raise SystemExit(f"{name}: label raster {gt_raw.shape} does not match the image {(crop.h, crop.w)}")
        gt = crop.apply(gt_raw)
        if road_class not in np.unique(gt):
            raise SystemExit(f"{name}: road class {road_class} (from {args.subset}) has no labeled pixel in its GT")
        sd_list.append(road_decoder.SceneData(name, road_class, tokens.cpu().numpy().astype(np.float32),
                                              image, gt, (gh, gw), args.patch_size))
        crops[name] = (crop, int((gt_raw > 0).sum() - (gt > 0).sum()))
        print(f"  embedded {i}/{len(scenes)}  {name}  ({gh}x{gw} = {gh * gw} patches, road class {road_class})")

    del model                                            # free the GPU for the decoders
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---- 2. leave-one-scene-out ------------------------------------------------------
    cfg = road_decoder.DecoderConfig(width=args.decoder_width, epochs=args.decoder_epochs, seed=args.seed,
                                    val_every=args.val_every)
    in_dim = sd_list[0].tokens.shape[1]
    by_name = {s.name: s for s in sd_list}
    print(f"Leave-one-scene-out: {len(sd_list)} folds, train on the other {len(sd_list) - 1} scenes each")
    fold_recs, rows, cms, prfs = [], [], [], []
    for res in road_decoder.loso_folds(sd_list, cfg):
        name, rec = res["scene"], res["rec"]
        fold_recs.append(rec)
        if res["cm"] is None:
            print(f"  fold {rec['fold']:>2}/{len(sd_list)}  {name:18s} SKIPPED: {rec['skipped']}")
            continue
        cms.append(res["cm"])
        prfs.append(res["prf"])
        sd = by_name[name]
        summary = road_decoder.fold_summary(res, cfg, in_dim, args.patch_size)
        crop, labeled_removed = crops[name]
        prepared = load_prepared_tiling(data / name)
        info = tiling.summarize_crops([crop], prepared)
        info["labeled_removed_px"] = labeled_removed + (prepared or {}).get("labeled_removed_px", 0)
        summary.update(mses[name])
        summary.update({"model": args.model, "weights": weights, "patch_size": args.patch_size,
                        "scene": name, "patches_total": int(sd.grid[0] * sd.grid[1]), "tiling": info})
        metrics.save_report(summary, out_dir / name, title=f"{name}  --  {args.model} ({weights})",
                            subtitle=f"road head  ·  leave-one-scene-out  ·  validation scene: {name}, "
                                     f"trained on the other {len(rec['train_scenes'])} scenes")
        masks = roads.pixel_road_masks(res["pred_px"], res["scored_px"], sd.gt, sd.road_class)
        roads.save_road_masks(masks, out_dir / name, sd.road_class)
        metrics.save_scene_loss_plots(rec["loss_curve"], out_dir / name, scene=name,
                                      steps_per_epoch=len(rec["train_scenes"]))      # true + running, this fold
        rows.append(summary)
        print(f"  fold {rec['fold']:>2}/{len(sd_list)}  {name:18s} OA {rec['oa']:.4f} | AA {rec['aa']:.4f} | "
              f"P {rec['precision']:.4f} | R {rec['recall']:.4f} | F1 {rec['f1']:.4f} | "
              f"{summary['n_scored_px']:,} test px | loss {rec['loss_curve'][0]:.3f} -> {rec['loss_curve'][-1]:.3f}")

    # ---- 3. one loss plot for the whole run -------------------------------------------
    loss_png = metrics.save_loss_plot(
        [{**r, "fold": r["held_out"]} for r in fold_recs], out_dir / "loss.png",
        title=f"Road decoder training loss -- leave-one-scene-out, {len(sd_list)} folds")
    if loss_png:
        print(f"Training-loss plot (every fold) -> {loss_png}")
    val_png = metrics.save_loss_plot(                                        # same look, validation scene's loss
        [{**r, "fold": r["held_out"]} for r in fold_recs], out_dir / "val_loss.png",
        title=f"Road decoder validation loss -- leave-one-scene-out, {len(sd_list)} folds",
        ylabel="Validation loss (weighted BCE)", key="val_loss_curve", every=args.val_every)
    if val_png:
        print(f"Validation-loss plot (every fold, every {args.val_every} steps) -> {val_png}")
    avg = metrics.save_average_loss_plots(fold_recs, out_dir)                # same folder as the workbook
    if avg:
        print(f"Average loss plots (true, running mean) -> {avg['true']}, {avg['running']}")
    (out_dir / "loso.json").write_text(json.dumps({
        "scheme": "leave-one-scene-out", "scenes": [s.name for s in sd_list],
        "road_class": {s.name: s.road_class for s in sd_list}, "seed": args.seed,
        "folds": [{k: v for k, v in r.items() if k not in ("loss_curve", "val_loss_curve")}
                  for r in fold_recs]}, indent=2))
    if len(rows) > 1:                                                         # the across-scene picture, with mean ± std
        scored = [r for r in fold_recs if not r["skipped"]]
        agg = metrics.summarize_folds(
            "road", [0, 1], np.sum(cms, axis=0),
            [{k: v for k, v in r.items() if k not in ("loss_curve", "val_loss_curve")} for r in fold_recs],
            prfs, [r["oa"] for r in scored], [r["aa"] for r in scored], len(fold_recs))
        agg.update({"metric_unit": "pixel", "class_names": ["not road", "road"], "n_scored_px": int(np.sum(cms)),
                    "evaluation": "leave-one-scene-out", "model": args.model, "weights": weights,
                    "mse_aligned": float(np.nanmean([r["mse_aligned"] for r in rows]))})
        metrics.save_report(agg, out_dir, stem="metrics_all_scenes",
                            title=f"All {len(rows)} validation scenes  --  {args.model} ({weights})",
                            subtitle=f"road head  ·  leave-one-scene-out  ·  mean ± std over {len(rows)} validation "
                                     f"scenes; confusion matrix pooled over their pixels")
        print(f"Across-scene metrics (mean ± std) -> {out_dir / 'metrics_all_scenes.png'}")
    if rows:
        mean = lambda k: float(np.mean([r[k] for r in rows]))                        # noqa: E731
        print(f"Mean over {len(rows)} validation scene(s): OA {mean('overall_accuracy'):.4f} | "
              f"AA {mean('average_accuracy'):.4f} | P {mean('precision'):.4f} | R {mean('recall'):.4f} | "
              f"F1 {mean('f1'):.4f}")


if __name__ == "__main__":
    main()
