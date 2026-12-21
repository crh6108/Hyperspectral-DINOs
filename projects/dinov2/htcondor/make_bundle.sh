#!/usr/bin/env bash
# Stage everything an OSPool run needs into htcondor/dist/, ready to copy to the access point.
# Run it on the machine that has the project and the data (Git Bash / WSL / Linux / macOS):
#
#   bash htcondor/make_bundle.sh [scenes-folder] [pca-tiles-folder]
#
# scenes-folder   the prepared road scenes: <Scene>/tiles/<Scene>.png + <Scene>/labels/<Scene>.npy
#                 + tiling.json, as scripts/prepare_hs_benchmarks.py writes them. Default
#                 data/hs_bench_road_hf_ps7 (cropped for PATCH SIZE 7). The job reads the patch size
#                 from these scenes, so they decide it.
# pca-tiles-folder the UNLABELED PCA tiles for self-supervised pretraining. Default data/pca_tiles, else
#                 ~/Downloads/pca_tiles.
#
# Line endings are normalised to LF here, because a Windows checkout turns them into CRLF and Linux
# then cannot run the scripts.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$HERE")
DATA=${1:-$ROOT/data/hs_bench_road_hf_ps7}
TILES=${2:-}
if [ -z "$TILES" ]; then
  for c in "$ROOT/data/pca_tiles" "$HOME/Downloads/pca_tiles"; do [ -d "$c" ] && { TILES=$c; break; }; done
fi
DIST=$HERE/dist
AP=cassius.henderson@ap40.uw.osg-htc.org

[ -d "$DATA" ] || { echo "no scenes folder: $DATA"; exit 1; }
n=$(ls "$DATA"/*/tiles/*.png 2>/dev/null | wc -l)
[ "$n" -ge 2 ] || { echo "$DATA holds $n prepared scenes; leave-one-scene-out needs at least 2"; exit 1; }
[ -n "$TILES" ] && [ -d "$TILES" ] || { echo "no PCA tiles folder (pass it as the 2nd argument): '$TILES'"; exit 1; }
t=$(ls "$TILES"/*.png 2>/dev/null | wc -l)
[ "$t" -ge 1 ] || { echo "$TILES holds no .png tiles"; exit 1; }
patch=$(sed -n 's/.*"patch_size": *\([0-9]*\).*/\1/p' "$(ls "$DATA"/*/tiling.json | head -1)")

rm -rf "$DIST"; mkdir -p "$DIST/logs"
STAGE=$(mktemp -d); trap 'rm -rf "$STAGE"' EXIT

# code: the project's scripts + the eodino package + configs + the vendored DINOv2 (no data, no outputs)
mkdir -p "$STAGE/dinov2/external"
cp -r "$ROOT/scripts" "$ROOT/src" "$ROOT/configs" "$STAGE/dinov2/"
cp -r "$ROOT/external/dinov2" "$STAGE/dinov2/external/"
find "$STAGE" -name __pycache__ -type d -prune -exec rm -rf {} +
tar czf "$DIST/dinov2_code.tar.gz" -C "$STAGE" dinov2

# the prepared scenes and the unlabeled tiles (unpacked into dinov2/data/{road,pca_tiles} on the worker)
tar czf "$DIST/road_data.tar.gz" -C "$DATA" --exclude=__pycache__ .
tar czf "$DIST/pca_tiles.tar.gz" -C "$TILES" --exclude=__pycache__ .

# job files, with LF line endings
for f in run_job.sh dinov2_loso.sub runs.txt; do
  sed 's/\r$//' "$HERE/$f" > "$DIST/$f"
done
chmod +x "$DIST/run_job.sh"

echo
echo "Bundled $n scenes (patch size ${patch:-?}) from $DATA and $t unlabeled tiles from $TILES:"
ls -lh "$DIST" | sed 's/^/  /'
cat <<EOF

Next:
  scp -r "$DIST" $AP:dinov2_job
  ssh $AP
  cd dinov2_job && condor_submit dinov2_loso.sub
EOF
