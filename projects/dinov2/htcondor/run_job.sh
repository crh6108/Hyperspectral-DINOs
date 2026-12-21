#!/usr/bin/env bash
# One OSPool / HTCondor job = one leave-one-scene-out run (scripts/infer.py + the workbook).
# HTCondor starts this inside the container, in a scratch directory that holds everything the submit
# file transferred in. You do not run it by hand (to try it on a laptop: see htcondor/README.md).
#
#   run_job.sh <name> <mode> <seed> <epochs>
#
#   name    run name; the results come back as results_<name>.tar.gz
#   mode    random   RANDOMLY initialised backbone, NO pretraining: score it as it is
#           scratch  RANDOMLY initialised backbone, WITH pretraining: DINOv2 self-supervised learning on
#                    the unlabeled PCA tiles (scripts/pretrain_ssl.py --from-scratch), then score those weights
#   seed    decoder seed (and the random-init seed of the 'random' mode)
#   epochs  decoder epochs per fold (one optimizer step per training scene per epoch)
#
# The patch size is whatever the prepared scenes in road_data.tar.gz were cropped for (patch 7 for
# data/hs_bench_road_hf_ps7); it is read from their tiling.json and used for the SSL run and the scoring.
#
# Inputs in the scratch directory: dinov2_code.tar.gz, road_data.tar.gz, pca_tiles.tar.gz.
# Output: results_<name>.tar.gz, ALWAYS written (also after a failure, with whatever was produced and
# a STATUS.txt), so HTCondor never holds the job over a missing output file. The SSL weights (*.pth,
# gigabytes) are NOT in it.
set -uo pipefail

NAME=${1:?usage: run_job.sh <name> <mode> <seed> <epochs>}
MODE=${2:?mode: random | scratch}
SEED=${3:-0}
EPOCHS=${4:-25}
SSL_BATCH=${SSL_BATCH:-8}                    # per-GPU SSL batch (a ViT-L at patch 7 is memory hungry)

WORK=$PWD
RESULT=results_${NAME}.tar.gz
STATUS=1
OUT=$WORK/outputs/$NAME                      # what is sent back
SSL_OUT=$WORK/ssl/$NAME                      # SSL checkpoints stay here (too big to send)

finish() {                                   # runs on every exit: package what exists, then report
  STATUS=$?                                  # the exit code the script is leaving with
  mkdir -p "$OUT"
  { echo "run:    $NAME ($MODE, seed $SEED, $EPOCHS decoder epochs)"
    echo "status: $STATUS (0 = ok)"
    echo "host:   $(hostname)"
    echo "ended:  $(date -u +%FT%TZ)"; } > "$OUT/STATUS.txt"
  tar czf "$WORK/$RESULT" -C "$WORK/outputs" "$NAME"
  echo "=== wrote $RESULT ($(du -h "$WORK/$RESULT" | cut -f1)), status $STATUS ==="
}
trap finish EXIT

case "$MODE" in random|scratch) ;; *) echo "!!! unknown mode '$MODE' (random | scratch)"; exit 2 ;; esac

# ---- environment: everything the job writes stays in the scratch directory ----------------------
export HOME=$WORK/home
export TORCH_HOME=$WORK/torch_cache MPLCONFIGDIR=$WORK/mpl XDG_CACHE_HOME=$WORK/cache
export PYTHONUSERBASE=$WORK/pyuser PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export XFORMERS_ENABLE_TRITON=1              # as run_benchmark.sh: avoids a bogus "Triton is needed" crash
mkdir -p "$HOME" "$TORCH_HOME" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$OUT"
PY=${PYTHON:-$(command -v python3 || command -v python)}
export PATH="$PYTHONUSERBASE/bin:$PATH"

echo "=== [$NAME] $(date -u +%FT%TZ) on $(hostname) ==="
echo "python: $PY ($($PY --version 2>&1))"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || echo "(no nvidia-smi)"

# ---- unpack the code, the prepared road scenes and the unlabeled tiles ---------------------------------
for f in dinov2_code.tar.gz road_data.tar.gz pca_tiles.tar.gz; do
  [ -f "$f" ] || { echo "!!! missing input $f"; exit 2; }
done
tar xzf dinov2_code.tar.gz                    # -> dinov2/{scripts,src,configs,external}
mkdir -p dinov2/data/road dinov2/data/pca_tiles
tar xzf road_data.tar.gz -C dinov2/data/road
[ "$MODE" = scratch ] && tar xzf pca_tiles.tar.gz -C dinov2/data/pca_tiles
cd dinov2

# ---- python packages: the container ships torch; add what it lacks (needs outbound internet) ----------
pipi() { $PY -m pip install --user --quiet --no-warn-script-location "$@" \
           || echo "[warn] pip install $* failed (no outbound internet?); see htcondor/Dockerfile"; }
need=()
$PY -c "import matplotlib" 2>/dev/null || need+=(matplotlib)
$PY -c "import sklearn"    2>/dev/null || need+=(scikit-learn)
$PY -c "import scipy"      2>/dev/null || need+=(scipy)
$PY -c "import PIL"        2>/dev/null || need+=(pillow)
$PY -c "import numpy"      2>/dev/null || need+=(numpy)
$PY -c "import xlsxwriter" 2>/dev/null || need+=(XlsxWriter)
if [ "$MODE" = scratch ]; then               # what Meta's training code imports on top of torch
  $PY -c "import omegaconf"  2>/dev/null || need+=(omegaconf)
  $PY -c "import fvcore"     2>/dev/null || need+=(fvcore)
  if ! $PY -c "import xformers" 2>/dev/null; then   # --no-deps: it must never replace the container's torch
    echo "installing xformers (no deps)"
    pipi --no-deps "xformers==0.0.32.post2"          # the build made for torch 2.8.0
  fi
fi
[ ${#need[@]} -gt 0 ] && { echo "installing missing packages: ${need[*]}"; pipi "${need[@]}"; }
$PY - <<'EOF' || { echo "!!! python environment is not usable"; exit 3; }
import torch, numpy, matplotlib, sklearn, PIL
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU ONLY")
EOF
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
  || echo "[warn] no CUDA device visible: this run will be very slow on the CPU"

# ---- patch size: whatever the prepared scenes were cropped for ----------------------------------------
PATCH=$($PY - <<'EOF'
import json, pathlib
fs = sorted(pathlib.Path("data/road").glob("*/tiling.json"))
print(json.loads(fs[0].read_text())["patch_size"] if fs else 14)
EOF
)
echo "scenes: $(ls data/road | tr '\n' ' ')"
echo "patch size $PATCH | mode $MODE | seed $SEED | $EPOCHS decoder epochs/fold"

# ---- WITH pretraining: SSL from random weights on the unlabeled tiles ------------------------------------
if [ "$MODE" = scratch ]; then
  echo "=== [$NAME] SSL pretrain FROM SCRATCH, patch $PATCH, batch $SSL_BATCH $(date -u +%T) ==="
  $PY scripts/pretrain_ssl.py --from-scratch --tiles data/pca_tiles --fraction 1.0 --patch-size "$PATCH" \
      --output "$SSL_OUT" --gpus 1 "train.batch_size_per_gpu=$SSL_BATCH"
  STATUS=$?
  [ -f "$SSL_OUT/training_metrics.json" ] && cp "$SSL_OUT/training_metrics.json" "$OUT/ssl_training_metrics.json"
  if [ "$STATUS" -ne 0 ] || [ ! -f "$SSL_OUT/model_final.rank_0.pth" ]; then
    echo "!!! SSL pretraining failed or left no model_final.rank_0.pth"
    [ "$STATUS" -eq 0 ] && STATUS=4
    exit "$STATUS"
  fi
  ckpt_arg=(--checkpoint "$SSL_OUT/model_final.rank_0.pth")         # score the NEW weights
else
  ckpt_arg=(--random-init)                                           # NO pretraining: random weights as built
fi

# ---- score: embed every scene once, then leave-one-scene-out over all of them -----------------------------
echo "=== [$NAME] leave-one-scene-out road detection $(date -u +%T) ==="
$PY scripts/infer.py --data data/road --patch-size "$PATCH" "${ckpt_arg[@]}" \
    --decoder-epochs "$EPOCHS" --seed "$SEED" --out "$OUT" 2>&1 | grep -v -i "xformers"
STATUS=${PIPESTATUS[0]}
if [ "$STATUS" -eq 0 ]; then
  $PY scripts/summarize_trial.py "$OUT" || echo "[warn] could not build the workbook"
fi
exit "$STATUS"
