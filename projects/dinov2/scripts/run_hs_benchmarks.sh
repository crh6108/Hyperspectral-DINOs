#!/usr/bin/env bash
# Prepare the HS benchmark cubes, run infer.py (+ metrics) per scene, then push the
# trial to s3://<bucket>/crh6108/results/<trial>/. Safe to run unattended.
# Run on the EC2 host from ~/dinov2 with data/hs_raw/ already synced from S3.
#
#   bash scripts/run_hs_benchmarks.sh <trial> <patch> <k|classes> [checkpoint]
#
#   bash scripts/run_hs_benchmarks.sh inf_patchsize14_kmeans2_trial1 14 2
#   bash scripts/run_hs_benchmarks.sh inf_patchsize2_kmeansk_trial1 2 classes \
#        outputs/ssl_patchsize2/model_final.rank_0.pth
#
# k=classes sets --kmeans-k to each scene's number of GT classes. Scenes without GT
# (KSC) have no class count, so they use $NOGT_K (default 13, KSC's published count).
set -uo pipefail

TRIAL=${1:-inf_patchsize14_kmeans2_trial1}
PATCH=${2:-14}
K=${3:-2}
CKPT=${4:-checkpoints/dinov2_vitl14_pretrain.pth}
NOGT_K=${NOGT_K:-13}
PY=.venv/bin/python
OUT=outputs/$TRIAL

$PY scripts/prepare_hs_benchmarks.py --raw data/hs_raw --out data/hs_bench || exit 1

failed=()
for dir in data/hs_bench/*/; do
  scene=$(basename "$dir")
  labels=()
  k=$K
  if [ -d "$dir/labels" ]; then
    labels=(--labels "$dir/labels")
    if [ "$K" = "classes" ]; then
      k=$($PY -c "import glob,numpy as np; print(len({int(c) for f in glob.glob('$dir/labels/*.npy') for c in np.unique(np.load(f)) if c > 0}))")
    fi
  elif [ "$K" = "classes" ]; then
    k=$NOGT_K
  fi
  echo "=== $scene (patch $PATCH, kmeans-k $k) $(date +%T) ==="
  $PY scripts/infer.py --data "$dir/tiles" --model dinov2_vitl14 --source local \
      --checkpoint "$CKPT" --patch-size "$PATCH" --kmeans-k "$k" \
      "${labels[@]}" --out "$OUT/$scene" || { echo "!!! $scene FAILED"; failed+=("$scene"); }
done

$PY scripts/summarize_trial.py "$OUT" || true
echo "=== pushing $OUT $(date +%T) ==="
$PY scripts/push_results.py --local "$OUT"
echo "=== ALL DONE $(date +%T); failed scenes: ${failed[*]:-none} ==="
