#!/usr/bin/env bash
# One SSL-pretrain -> scored-inference experiment, end to end, pushed to S3.
#
# Continues DINOv2 SSL pretraining (ViT-L/14) on the PCA tiles, optionally mixing in
# a fraction of the HS-SingleScene benchmark tiles, then runs scored inference over
# every HS benchmark scene (KMeans k = each scene's GT class count) and pushes both
# the results and the trained weights to s3://<bucket>/crh6108/.
#
#   bash scripts/run_ssl_benchmark.sh <benchmark_fraction> <run_name>
#
#   bash scripts/run_ssl_benchmark.sh 0   ssl_patchsize14_kmeansk_benchmark0
#   bash scripts/run_ssl_benchmark.sh 0.3 ssl_patchsize14_kmeansk_benchmark30
#
# Run on the EC2 host from ~/dinov2 with data/pca_tiles/ and data/hs_raw/ already
# present. XFORMERS_ENABLE_TRITON=1 is required on the Tesla T4 (sm_75); harmless on
# sm>=8.0 GPUs. NOGT_K (default 13, KSC's published count) sets the visual k for
# scenes without GT.
#
# SSL_BATCH: per-GPU batch (default 8). The config's 16 OOMs patch-14 ViT-L on the
# 15 GB T4; 8 fits with headroom. Drop to 4 on an even smaller card. Run time is set
# by the iteration schedule (~500 iters), not the batch size.
set -uo pipefail
export XFORMERS_ENABLE_TRITON=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

BENCH_FRACTION=${1:?usage: run_ssl_benchmark.sh <benchmark_fraction> <run_name>}
NAME=${2:?usage: run_ssl_benchmark.sh <benchmark_fraction> <run_name>}
PATCH=14
PCA_FRACTION=${PCA_FRACTION:-1.0}   # fraction of the 136 PCA tiles used for SSL
SSL_BATCH=${SSL_BATCH:-8}           # per-GPU batch; config's 16 OOMs the T4 at patch 14
NOGT_K=${NOGT_K:-13}
PY=.venv/bin/python
OUT=outputs/$NAME
CKPT=$OUT/model_final.rank_0.pth

echo "=== [$NAME] prepare HS benchmarks $(date +%T) ==="
$PY scripts/prepare_hs_benchmarks.py --raw data/hs_raw --out data/hs_bench || exit 1

echo "=== [$NAME] SSL pretrain (patch $PATCH, pca_frac $PCA_FRACTION, bench_frac $BENCH_FRACTION) $(date +%T) ==="
$PY scripts/pretrain_ssl.py \
    --tiles data/pca_tiles --fraction "$PCA_FRACTION" --patch-size "$PATCH" \
    --local-weights checkpoints/dinov2_vitl14_pretrain.pth \
    --benchmark-tiles data/hs_bench --benchmark-fraction "$BENCH_FRACTION" \
    --output "$OUT" --gpus 1 "train.batch_size_per_gpu=$SSL_BATCH" || exit 1

[ -f "$CKPT" ] || { echo "!!! no checkpoint at $CKPT after SSL"; exit 1; }

failed=()
for dir in data/hs_bench/*/; do
  scene=$(basename "$dir")
  labels=()
  k=$NOGT_K
  if [ -d "$dir/labels" ]; then
    labels=(--labels "$dir/labels")
    k=$($PY -c "import glob,numpy as np; print(len({int(c) for f in glob.glob('$dir/labels/*.npy') for c in np.unique(np.load(f)) if c > 0}))")
  fi
  echo "=== [$NAME] $scene (patch $PATCH, kmeans-k $k) $(date +%T) ==="
  $PY scripts/infer.py --data "$dir/tiles" --model dinov2_vitl14 --source local \
      --checkpoint "$CKPT" --patch-size "$PATCH" --kmeans-k "$k" \
      "${labels[@]}" --out "$OUT/$scene" || { echo "!!! $scene FAILED"; failed+=("$scene"); }
done

$PY scripts/summarize_trial.py "$OUT" || true

echo "=== [$NAME] push results -> results/$NAME $(date +%T) ==="
$PY scripts/push_results.py --local "$OUT" --dest "results/$NAME"
echo "=== [$NAME] push weights -> weights/$NAME $(date +%T) ==="
$PY scripts/push_results.py --local "$OUT" --dest "weights/$NAME" --pattern "model_final.rank_0.pth"

echo "=== [$NAME] ALL DONE $(date +%T); failed scenes: ${failed[*]:-none} ==="
