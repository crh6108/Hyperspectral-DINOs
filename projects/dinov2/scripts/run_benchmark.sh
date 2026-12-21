#!/usr/bin/env bash
# One experiment, start to finish: fetch + prepare the 13 road-detection benchmarks, (optionally) run
# SSL on unlabeled tiles, embed every scene with a frozen DINOv2, train and score the road decoder
# LEAVE-ONE-SCENE-OUT, build the results workbook, and (optionally) push to S3.
#
#   bash scripts/run_benchmark.sh <run_name> [options]
#
# Examples
#   # Meta's weights, 13-fold leave-one-scene-out, push results to S3
#   bash scripts/run_benchmark.sh ots_road_loso_ps14_v1 --ckpt checkpoints/dinov2_vitl14_pretrain.pth
#
#   # same, kept on this machine
#   bash scripts/run_benchmark.sh try1 --ckpt checkpoints/dinov2_vitl14_pretrain.pth --no-push
#
#   # Track 1 first: continue SSL on the unlabeled PCA tiles, then score those weights
#   bash scripts/run_benchmark.sh ssl_road_loso_ps14_v1 --ssl --ckpt checkpoints/dinov2_vitl14_pretrain.pth
#
#   # Track 1 from RANDOM weights (Meta's weights never loaded), then score those weights
#   bash scripts/run_benchmark.sh scratch_road_loso_ps14_v1 --scratch
#
# The only head is the road decoder (patch embeddings upsampled to pixels, fused with each pixel's
# spectral values, classified by an MLP with a 2-unit hidden layer). The only protocol is
# leave-one-scene-out: for each of the 13 scenes in configs/HS-SingleScene-RoadDet.txt, a fresh
# decoder is trained on the labeled pixels of the other 12 and scored on the validation scene. Per scene
# you get road_pred.png / road_gt.png / road_compare.png and metrics.json; per run one loss.png (the
# decoder's training loss per step, every fold on one plot) and one workbook.
#
# Options (all optional)
#   --patch N                  DINOv2 patch size = tile size in pixels   (default 14)
#   --ckpt FILE                local weights. Omit to download Meta's weights (needs internet;
#                              the ARL EC2 box is air-gapped, so stage the file and pass it).
#                              With --ssl this is the weights the SSL run starts from.
#   --ssl                      run SSL pretraining on data/pca_tiles first; the result
#                              (outputs/<run_name>/model_final.rank_0.pth) is then scored
#   --scratch                  like --ssl, but the SSL run starts from RANDOM weights and uses
#                              the long schedule in configs/ssl_scratch_vitl14.yaml. Cannot be
#                              combined with --ckpt. Scoring is unchanged: the new backbone is
#                              frozen and the decoder is trained on its embeddings as usual.
#   --random                   score a RANDOMLY initialised backbone with no training at all (the
#                              control for --scratch). Cannot be combined with --ssl / --scratch /
#                              --ckpt. The random init is seeded by --seed.
#   --seed N                   decoder / random-init seed                (default 0)
#   --decoder-epochs N         passes over the train scenes per fold; one optimizer step per
#                              whole scene, so 12 train scenes = 12 steps per epoch (default 25)
#   --only "A B C"             run just these scenes (they are then the whole leave-one-out pool)
#   --no-push                  keep everything local (no S3 upload)
#   --push-weights             also upload the SSL weights to weights/<run_name>
#
# Environment overrides for the SSL step:  SSL_BATCH=N (per-GPU batch, default 8)  and
# SSL_BASE_LR=X (optim.base_lr; default = the config's). The peak learning rate is
# base_lr * sqrt(batch / 1024), so a small batch needs a larger base_lr to learn at the same speed.
#
# Needs S3 access for the road scenes (scripts/fetch_road_scenes.py) unless data/hs_raw_road/ is
# already filled, and, with --ssl, data/pca_tiles/. Run from the project folder. Local-only works
# with --no-push; with S3, set EODINO_* (see configs/aws.yaml).
set -uo pipefail
export XFORMERS_ENABLE_TRITON=1                          # needed on the Tesla T4 (sm_75); harmless elsewhere
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # fewer GPU out-of-memory errors

NAME=${1:?usage: run_benchmark.sh <run_name> [options]   (see the header of this file)}
shift

# ---- defaults, then options --------------------------------------------------------
PATCH=14; CKPT=""; SSL=0; SCRATCH=0; RANDINIT=0; SEED=0; EPOCHS=25; ONLY=""; PUSH=1; PUSH_WEIGHTS=0
SSL_BATCH=${SSL_BATCH:-8}            # per-GPU SSL batch; the config's 16 runs out of memory on a 15 GB T4
SSL_BASE_LR=${SSL_BASE_LR:-}         # optional: override optim.base_lr for the SSL step (peak lr = base_lr * sqrt(batch/1024))
PY=${PY:-.venv/bin/python}           # python to use; override with PY=python
while [ $# -gt 0 ]; do
  case "$1" in
    --patch)         PATCH=$2; shift 2 ;;
    --ckpt)          CKPT=$2; shift 2 ;;
    --seed)          SEED=$2; shift 2 ;;
    --decoder-epochs) EPOCHS=$2; shift 2 ;;
    --only)          ONLY=$2; shift 2 ;;
    --ssl)           SSL=1; shift ;;
    --scratch)       SSL=1; SCRATCH=1; shift ;;        # scratch is SSL, from random weights
    --random)        RANDINIT=1; shift ;;              # random weights, NO training at all (control)
    --no-push)       PUSH=0; shift ;;
    --push-weights)  PUSH_WEIGHTS=1; shift ;;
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

# ---- 1. fetch + prepare the 13 road scenes (crop to whole patches; writes tiling.json) ------
RAW=data/hs_raw_road; BENCH=data/hs_bench_road; SUBSET=configs/HS-SingleScene-RoadDet.txt
echo "=== [$NAME] fetch road scenes from S3 -> $RAW $(date +%T) ==="
$PY scripts/fetch_road_scenes.py --subset "$SUBSET" --out "$RAW" || exit 1
echo "=== [$NAME] prepare road benchmarks, patch $PATCH $(date +%T) ==="
$PY scripts/prepare_hs_benchmarks.py --raw "$RAW" --out "$BENCH" --patch-size "$PATCH" --road-subset "$SUBSET" || exit 1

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
only_arg=()
[ -n "$ONLY" ] && only_arg=(--only $ONLY)                # unquoted on purpose: "A B C" -> three arguments

# ---- 3. embed every scene once, then leave-one-scene-out over all of them ------------------------
echo "=== [$NAME] leave-one-scene-out road detection (patch $PATCH, $EPOCHS decoder epochs/fold) $(date +%T) ==="
$PY scripts/infer.py --data "$BENCH" --subset "$SUBSET" "${only_arg[@]}" --patch-size "$PATCH" \
    "${ckpt_arg[@]}" --decoder-epochs "$EPOCHS" --seed "$SEED" --out "$OUT" || { echo "!!! infer.py FAILED"; exit 1; }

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

echo "=== [$NAME] ALL DONE $(date +%T); workbook: $OUT/$NAME.xlsx, loss plot: $OUT/loss.png ==="
