#!/usr/bin/env bash
# One SSL-pretrain -> scored-inference-with-linear-probe-CV experiment, pushed to S3.
#
# Deviates from run_ssl_benchmark.sh in three ways, per the requested experiment:
#   1. SSL pretrains on the UNLABELED pca_tiles only (--benchmark-fraction 0; no
#      benchmark tiles mixed into SSL). The "benchmark30" in the name refers to the
#      downstream 30:70 labeled split, not SSL mixing.
#   2. Each scored infer.py run adds --k-folds 10: a pooled 10-fold linear-probe CV
#      over labeled PIXEL samples (train on folds, score the held-out fold), writing
#      cv_metrics.{png,json} alongside the unsupervised metrics.{png,json}.
#   3. Results and weights are pushed to the fixed S3 folder name below.
#
#   bash scripts/run_ssl_probe_kcv10.sh
#
# Run on the EC2 host (Tesla T4, sm_75) from ~/dinov2 with data/pca_tiles/ and
# data/hs_raw/ present and checkpoints/dinov2_vitl14_pretrain.pth staged.
set -uo pipefail
export XFORMERS_ENABLE_TRITON=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

NAME=ssl_patchsize14_kmeansk_benchmark30_kcv10
PATCH=14
KFOLDS=10
SSL_BATCH=${SSL_BATCH:-8}            # per-GPU batch; config's 16 OOMs patch-14 ViT-L on the T4
NOGT_K=${NOGT_K:-13}                 # visual KMeans k for scenes without GT (KSC)
PY=.venv/bin/python
OUT=outputs/$NAME
CKPT=$OUT/model_final.rank_0.pth

echo "=== [$NAME] prepare HS benchmarks $(date +%T) ==="
$PY scripts/prepare_hs_benchmarks.py --raw data/hs_raw --out data/hs_bench || exit 1

echo "=== [$NAME] SSL pretrain (patch $PATCH, UNLABELED pca_tiles, no bench mixing) $(date +%T) ==="
$PY scripts/pretrain_ssl.py \
    --tiles data/pca_tiles --fraction 1.0 --patch-size "$PATCH" \
    --local-weights checkpoints/dinov2_vitl14_pretrain.pth \
    --benchmark-fraction 0 \
    --output "$OUT" --gpus 1 "train.batch_size_per_gpu=$SSL_BATCH" || exit 1

[ -f "$CKPT" ] || { echo "!!! no checkpoint at $CKPT after SSL"; exit 1; }

failed=()
for dir in data/hs_bench/*/; do
  scene=$(basename "$dir")
  labels=()
  kfold=()
  k=$NOGT_K
  if [ -d "$dir/labels" ]; then
    labels=(--labels "$dir/labels")
    kfold=(--k-folds "$KFOLDS")
    k=$($PY -c "import glob,numpy as np; print(len({int(c) for f in glob.glob('$dir/labels/*.npy') for c in np.unique(np.load(f)) if c > 0}))")
  fi
  echo "=== [$NAME] $scene (patch $PATCH, kmeans-k $k) $(date +%T) ==="
  $PY scripts/infer.py --data "$dir/tiles" --model dinov2_vitl14 --source local \
      --checkpoint "$CKPT" --patch-size "$PATCH" --kmeans-k "$k" \
      "${labels[@]}" "${kfold[@]}" --out "$OUT/$scene" \
      || { echo "!!! $scene FAILED"; failed+=("$scene"); }
done

$PY scripts/summarize_trial.py "$OUT" || true

echo "=== [$NAME] push results -> results/$NAME $(date +%T) ==="
$PY scripts/push_results.py --local "$OUT" --dest "results/$NAME"
echo "=== [$NAME] push weights -> weights/$NAME $(date +%T) ==="
$PY scripts/push_results.py --local "$OUT" --dest "weights/$NAME" --pattern "model_final.rank_0.pth"

echo "=== [$NAME] ALL DONE $(date +%T); failed scenes: ${failed[*]:-none} ==="
