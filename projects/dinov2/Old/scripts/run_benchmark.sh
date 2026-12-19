#!/usr/bin/env bash
# One experiment, start to finish: prepare the HS benchmark scenes, (optionally) run SSL
# on unlabeled tiles, score every scene with a head trained on Meta's (or your) weights,
# build the results workbook, and (optionally) push to S3.
#
#   bash scripts/run_benchmark.sh <run_name> [options]
#
# Examples
#   # Meta's weights, MLP head, 70:30 cross-validation, push results to S3
#   bash scripts/run_benchmark.sh ots_mlp_ps14_v1 --ckpt checkpoints/dinov2_vitl14_pretrain.pth
#
#   # same, but a single 70:30 split, kept on this machine
#   bash scripts/run_benchmark.sh try1 --ckpt checkpoints/dinov2_vitl14_pretrain.pth \
#       --split "70 30 0" --no-push
#
#   # Track 1 first: continue SSL on the unlabeled PCA tiles, then score those weights
#   bash scripts/run_benchmark.sh ssl_mlp_ps14_v1 --ssl --ckpt checkpoints/dinov2_vitl14_pretrain.pth
#
#   # Track 1 from RANDOM weights (Meta's weights never loaded), then score those weights
#   bash scripts/run_benchmark.sh scratch_mlp_ps14_v1 --scratch
#
# Options (all optional)
#   --head mlp|logreg|kmeans|road   what is trained on the train patches (default mlp).
#                              road = upsampling segmentation decoder on the road-detection subset:
#                              DINO patch embeddings are upsampled to pixel resolution, fused with
#                              each pixel's spectral values, and classified by an MLP with a 2-unit
#                              hidden layer. Scored PER PIXEL (road vs labeled not-road), plus
#                              per-scene road_pred.png / road_gt.png / road_compare.png, and loss.png
#                              (the decoder's training loss per step, every CV fold on one plot)
#   --split "TRAIN TEST CV"    patch ratio + 1 for CV / 0 for one split  (default "70 30 1")
#   --patch N                  DINOv2 patch size = tile size in pixels   (default 14)
#   --ckpt FILE                local weights. Omit to download Meta's weights (needs internet;
#                              the ARL EC2 box is air-gapped, so stage the file and pass it).
#                              With --ssl this is the weights the SSL run starts from.
#   --ssl                      run SSL pretraining on data/pca_tiles first; the result
#                              (outputs/<run_name>/model_final.rank_0.pth) is then scored
#   --scratch                  like --ssl, but the SSL run starts from RANDOM weights and uses
#                              the long schedule in configs/ssl_scratch_vitl14.yaml. Cannot be
#                              combined with --ckpt. Scoring is unchanged: the new backbone is
#                              frozen and the head is trained on its embeddings as usual.
#   --random                   score a RANDOMLY initialised backbone with no training at all (the
#                              control for --scratch). Cannot be combined with --ssl / --scratch /
#                              --ckpt. The random init is seeded by --seed.
#   --seed N                  split seed                                (default 0)
#
# Environment overrides for the SSL step:  SSL_BATCH=N (per-GPU batch, default 8)  and
# SSL_BASE_LR=X (optim.base_lr; default = the config's). The peak learning rate is
# base_lr * sqrt(batch / 1024), so a small batch needs a larger base_lr to learn at the same speed.
#   --no-push                  keep everything local (no S3 upload)
#   --push-weights             also upload the SSL weights to weights/<run_name>
#
# Needs data/hs_raw/ (the raw HS cubes) and, with --ssl, data/pca_tiles/. Run from the
# project folder. Local-only works with --no-push; with S3, set EODINO_* (see configs/aws.yaml).
set -uo pipefail
export XFORMERS_ENABLE_TRITON=1                          # needed on the Tesla T4 (sm_75); harmless elsewhere
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # fewer GPU out-of-memory errors

NAME=${1:?usage: run_benchmark.sh <run_name> [options]   (see the header of this file)}
shift

# ---- defaults, then options --------------------------------------------------------
HEAD=mlp; SPLIT="70 30 1"; PATCH=14; CKPT=""; SSL=0; SCRATCH=0; RANDINIT=0; SEED=0; PUSH=1; PUSH_WEIGHTS=0
SSL_BATCH=${SSL_BATCH:-8}            # per-GPU SSL batch; the config's 16 runs out of memory on a 15 GB T4
SSL_BASE_LR=${SSL_BASE_LR:-}         # optional: override optim.base_lr for the SSL step (peak lr = base_lr * sqrt(batch/1024))
NOGT_K=${NOGT_K:-13}                # picture clusters for a scene with no labels (KSC's published class count)
PY=${PY:-.venv/bin/python}           # python to use; override with PY=python
while [ $# -gt 0 ]; do
  case "$1" in
    --head)         HEAD=$2; shift 2 ;;
    --split)        SPLIT=$2; shift 2 ;;
    --patch)        PATCH=$2; shift 2 ;;
    --ckpt)         CKPT=$2; shift 2 ;;
    --seed)         SEED=$2; shift 2 ;;
    --ssl)          SSL=1; shift ;;
    --scratch)      SSL=1; SCRATCH=1; shift ;;        # scratch is SSL, from random weights
    --random)       RANDINIT=1; shift ;;              # random weights, NO training at all (control)
    --no-push)      PUSH=0; shift ;;
    --push-weights) PUSH_WEIGHTS=1; shift ;;
    *) echo "unknown option: $1 (see the header of this file)"; exit 2 ;;
  esac
done
if [ "$SCRATCH" = 1 ] && [ -n "$CKPT" ]; then            # contradictory: check before anything slow runs
  echo "--scratch trains from random weights, so it cannot take --ckpt (drop one; --ssl --ckpt warm-starts instead)"
  exit 2
fi
if [ "$RANDINIT" = 1 ] && { [ "$SSL" = 1 ] || [ -n "$CKPT" ]; }; then
  echo "--random scores an UNTRAINED backbone, so it cannot be combined with --ssl / --scratch / --ckpt"
  exit 2
fi
OUT=outputs/$NAME                    # everything for this run lands here

# ---- 1. prepare the scenes (crop to whole patches; writes tiling.json) --------------
# --head road: the road-detection subset (configs/HS-SingleScene-RoadDet.txt) is fetched from
# S3 HS-Benchmarks/ and prepared into its own folders; each scene also gets binary road masks.
RAW=data/hs_raw; BENCH=data/hs_bench; ROAD_SUBSET=configs/HS-SingleScene-RoadDet.txt
prep_arg=()
if [ "$HEAD" = road ]; then
  RAW=data/hs_raw_road; BENCH=data/hs_bench_road; prep_arg=(--road-subset "$ROAD_SUBSET")
  echo "=== [$NAME] fetch road subset from S3 -> $RAW $(date +%T) ==="
  $PY scripts/fetch_road_scenes.py --subset "$ROAD_SUBSET" --out "$RAW" || exit 1
fi
echo "=== [$NAME] prepare HS benchmarks, patch $PATCH $(date +%T) ==="
$PY scripts/prepare_hs_benchmarks.py --raw "$RAW" --out "$BENCH" --patch-size "$PATCH" "${prep_arg[@]}" || exit 1

# ---- 2. optional Track 1: SSL on UNLABELED tiles ---------------------------------------
if [ "$SSL" = 1 ]; then
  weights_arg=()
  lr_arg=()
  [ -n "$SSL_BASE_LR" ] && lr_arg=("optim.base_lr=$SSL_BASE_LR")
  if [ "$SCRATCH" = 1 ]; then
    echo "=== [$NAME] SSL pretrain FROM SCRATCH (random init) on data/pca_tiles (patch $PATCH) $(date +%T) ==="
    weights_arg=(--from-scratch)
  else
    echo "=== [$NAME] SSL pretrain on data/pca_tiles (patch $PATCH) $(date +%T) ==="
    [ -n "$CKPT" ] && weights_arg=(--local-weights "$CKPT")
  fi
  $PY scripts/pretrain_ssl.py --tiles data/pca_tiles --fraction 1.0 --patch-size "$PATCH" \
      "${weights_arg[@]}" --output "$OUT" --gpus 1 "train.batch_size_per_gpu=$SSL_BATCH" "${lr_arg[@]}" || exit 1
  CKPT=$OUT/model_final.rank_0.pth                       # score the NEW weights
  [ -f "$CKPT" ] || { echo "!!! no checkpoint at $CKPT after SSL"; exit 1; }
fi
ckpt_arg=()
[ -n "$CKPT" ] && ckpt_arg=(--checkpoint "$CKPT")        # no --checkpoint = Meta's weights from the hub
[ "$RANDINIT" = 1 ] && ckpt_arg=(--random-init)          # untrained backbone: nothing loaded at all

# ---- 3. score every scene ------------------------------------------------------------------
failed=()
for dir in "$BENCH"/*/; do
  scene=$(basename "$dir")
  labels=()
  k_arg=()                                                  # with labels, infer.py uses the class count
  if [ "$HEAD" = road ]; then
    road_cls=$($PY scripts/fetch_road_scenes.py --subset "$ROAD_SUBSET" --class-of "$scene") \
      || { echo "!!! $scene FAILED (no road class in $ROAD_SUBSET)"; failed+=("$scene"); continue; }
    k_arg=(--road-class "$road_cls")
  fi
  if [ -d "$dir/labels" ]; then
    labels=(--labels "$dir/labels")
  else
    k_arg+=(--kmeans-k "$NOGT_K")                           # no labels (KSC): panels only, with NOGT_K clusters
  fi
  echo "=== [$NAME] $scene (head $HEAD, split $SPLIT) $(date +%T) ==="
  # $SPLIT is unquoted on purpose: "70 30 1" must become three separate arguments
  $PY scripts/infer.py --data "$dir/tiles" "${labels[@]}" "${k_arg[@]}" --patch-size "$PATCH" \
      "${ckpt_arg[@]}" --head "$HEAD" --split $SPLIT --seed "$SEED" --out "$OUT/$scene" \
      || { echo "!!! $scene FAILED"; failed+=("$scene"); }
done

# ---- 4. one workbook for the whole run -----------------------------------------------------------
$PY scripts/summarize_trial.py "$OUT" || echo "!!! could not build the workbook"

# ---- 5. optional push -------------------------------------------------------------------------------
if [ "$PUSH" = 1 ]; then
  echo "=== [$NAME] push results -> results/$NAME (weights excluded) $(date +%T) ==="
  $PY scripts/push_results.py --local "$OUT" --dest "results/$NAME" --exclude "*.pth"
  if [ "$PUSH_WEIGHTS" = 1 ] && [ "$SSL" = 1 ]; then
    echo "=== [$NAME] push weights -> weights/$NAME $(date +%T) ==="
    $PY scripts/push_results.py --local "$OUT" --dest "weights/$NAME" --pattern "model_final.rank_0.pth"
  fi
else
  echo "=== [$NAME] --no-push: results stay in $OUT ==="
fi

echo "=== [$NAME] ALL DONE $(date +%T); failed scenes: ${failed[*]:-none}; workbook: $OUT/$NAME.xlsx ==="
