# DINOv2 project — eodino pipeline

Road detection on hyperspectral-derived PCA imagery with
[facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) (vendored
as a submodule under `external/dinov2`). The DINOv2 backbone stays **frozen**; a small
road decoder is trained on the labeled pixels of 12 scenes and scored, per pixel, on the
13th (**leave-one-scene-out**, over the 13 road benchmarks in `configs/HS-SingleScene-RoadDet.txt`).

## Two tracks

```
Track 1 (optional)   SSL pretraining on UNLABELED PCA tiles  ──►  new weights
                                                                     │
Track 2              frozen DINOv2 (Meta's weights, or Track 1's) ◄──┘
                       └─► 1 embedding per patch, for every scene
                            ─► leave-one-scene-out: train the road decoder on 12 scenes,
                               score it per pixel on the validation one (13 folds)
                            ─► metrics.json / metrics.png / road masks / 2 loss plots per scene,
                               loss.png + val_loss.png + 2 fold-average loss plots per run
                            ─► ONE workbook per run  (<run>.xlsx, one sheet per scene + a MEAN row;
                                         OA / AA / precision / recall / F1, mean ± std across scenes)
```

A **tile is one patch**: the `--patch-size` × `--patch-size` square (14 for the official
weights) that DINOv2 turns into one vector. Benchmark scenes are never resized — a few
border rows/columns are cropped so height and width divide by the patch size
(Salinas 512×217 → 504×210, 540 tiles, ~5% of pixels removed), and the pixels removed are
reported in the workbook.

The earlier protocol (sklearn `mlp` / `logreg` / `kmeans` heads on a random train/test split of each
scene's patches, with k-fold CV, over 7 older benchmarks) was retired. Its code is kept in
[`Old/`](Old/) (same layout as `src/`, `scripts/`, `tests/`) and is not wired into anything.

Code lives in `src/eodino/` (see `src/eodino/README.md` for the module map).
`LESSON_PLAN.md` walks through every file for beginners.

## Layout
| Path | Purpose | Tracked? |
|------|---------|----------|
| `external/dinov2/` | Upstream DINOv2 (submodule, pinned) | yes (ref) |
| `src/eodino/` | Pipeline code | yes |
| `scripts/` | Entrypoints (`infer.py`, `run_benchmark.sh`, …) | yes |
| `tests/` | Offline tests (no GPU, no weights, no network) | yes |
| `configs/` | AWS + SSL configs | yes |
| `Old/` | The retired patch-split / CV / sklearn-heads implementation, verbatim; `Old/windowed/` is the random-window decoder training (+ banded prediction) that whole-scene training replaced | yes |
| `REMOVED_CODE.txt` | Everything deleted in the earlier tiling/`--split` cleanup, with reasons | yes |
| `data/`, `checkpoints/`, `outputs/` | Images / weights / results | no (gitignored) |

## Environment
Python 3.12. Install a CUDA 12.8+ PyTorch build, then the rest:
```bash
git submodule update --init --recursive
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```
Compute runs on an **EC2 GPU instance** (or any machine with the files — nothing requires
S3 except the optional pull/push steps). Embedding a whole scene is one forward pass, so GPU
memory grows with the scene's patch count; the largest scenes (Chikusei and Houston18, ~29,000
patches at patch 14) are the ones to watch on a 15 GB T4. Decoder training also runs one whole
scene per step: measured peak on an 8 GB laptop GPU is ~3.8 GiB at patch 14 and ~6.2 GiB at patch 7. SSL pretraining needs a larger GPU or a lower
`train.batch_size_per_gpu`.

## Local or AWS
| Step | Local-only | With ARL S3 |
|------|-----------|-------------|
| Images | `--data <folder>` that already holds them | `--s3-prefix s3://…` fills an **empty** `--data` folder |
| Labels | `--labels <file or folder>` | `--labels s3://…` (downloaded first) |
| Results | stay in `outputs/<run>/` (`--no-push`) | `push_results.py` → `results/<run>/` |

Credentials: standard boto3 chain, or a named profile via `EODINO_ARL_PROFILE`. Bucket,
prefix and region are overridable via env / `configs/aws.yaml`; no secrets in the repo.

## Run

**One command for a whole experiment** (prepare scenes → score every scene → workbook → push):
```bash
# Meta's weights staged on disk (the ARL EC2 box is air-gapped), 13-fold leave-one-scene-out, no upload
bash scripts/run_benchmark.sh ots_road_loso_ps14_v1 \
    --ckpt checkpoints/dinov2_vitl14_pretrain.pth --no-push

# Track 1 first: continue SSL on the unlabeled tiles, then score those weights
bash scripts/run_benchmark.sh ssl_road_loso_ps14_v1 --ssl --ckpt checkpoints/dinov2_vitl14_pretrain.pth

# Track 1 from RANDOM weights (Meta's weights are never loaded), then score those weights
bash scripts/run_benchmark.sh scratch_road_loso_ps14_v1 --scratch

# a quick 3-scene trial (they become the whole leave-one-out pool)
bash scripts/run_benchmark.sh try1 --ckpt checkpoints/dinov2_vitl14_pretrain.pth --no-push \
    --only "Pavia_University Pavia_Center Trento" --decoder-epochs 10
```
Options: `--patch N`, `--seed N`, `--decoder-epochs N`, `--only "A B C"`, `--ssl`, `--scratch`,
`--random`, `--no-push`, `--push-weights`.

The road decoder trains on **whole scenes**: one optimizer step is one forward/backward pass over one
entire training scene (all of its labeled pixels, once), and an epoch visits every training scene
once in a shuffled order. A fold with 12 training scenes therefore takes 12 steps per epoch
(`--decoder-epochs`, default 25 = 300 steps). Nothing is cropped, so no region is repeated. Prediction
is also one pass over the whole validation scene.

`--scratch` trains the SSL model from random initialization (`pretrain_ssl.py --from-scratch`,
long schedule in `configs/ssl_scratch_vitl14.yaml`) and then scores it exactly like any other
checkpoint: backbone frozen, decoder trained on its patch embeddings. It cannot be combined with
`--ckpt`. Treat the result as a small-data experiment; compare it against Meta's weights and
against an untrained backbone before drawing conclusions. See the header of the script.

**Or step by step**
```bash
python scripts/sync_pca_tiles.py --local data/pca_tiles        # (S3) pull the unlabeled tiles
python scripts/fetch_road_scenes.py --out data/hs_raw_road     # (S3) the 13 road cubes + GT
python scripts/prepare_hs_benchmarks.py --raw data/hs_raw_road --out data/hs_bench_road --patch-size 14
python scripts/infer.py --data data/hs_bench_road \
    --checkpoint checkpoints/dinov2_vitl14_pretrain.pth --out outputs/road_loso
python scripts/summarize_trial.py outputs/<run>                # -> outputs/<run>/<run>.xlsx
python scripts/push_results.py --local outputs/<run> --exclude "*.pth"   # (S3)
```
`infer.py` embeds every scene once, then runs one fold per scene: a fresh decoder is trained on the
labeled pixels of the other scenes and scored on every labeled pixel of the validation one (road vs
labeled not-road; each scene's road class id comes from `configs/HS-SingleScene-RoadDet.txt`). The
decoder's training loss for every fold is drawn on one plot, `outputs/<run>/loss.png`.

Loss plots written per run (all from the decoder's recorded loss, one value per optimizer step = one
whole training scene):

| File | Where | What |
|------|-------|------|
| `loss_curve_true.png` | `outputs/<run>/<Scene>/` | that scene's fold: the loss of every step |
| `loss_curve_running.png` | `outputs/<run>/<Scene>/` | the same curve as a trailing mean (window ~7% of the run) |
| `loss_average_true.png` | `outputs/<run>/` (next to the `.xlsx`) | mean over folds of the true loss, step by step, with a lowest-to-highest band |
| `loss_average_running.png` | `outputs/<run>/` | mean over folds of each fold's running mean, with the same band |
| `loss.png` | `outputs/<run>/` | every fold's curve on one set of axes |
| `val_loss.png` | `outputs/<run>/` | same layout, for the validation loss, i.e. the validation scene's loss (same weighted BCE), scored every `--val-every` (default 4) optimizer steps; `--val-every 0` turns it off. Watched only, never used to stop or pick weights |

The per-scene files are written as soon as that fold finishes. The averages need every fold to have the
same number of steps (always true here: 12 train scenes per fold) and are refused otherwise.
Because a trailing mean is linear, the average of the running means equals the running mean of the
average; the two averaged plots differ only in smoothing.

**Smoke test the stack:** `python scripts/train_one_image.py`.

## Tests (offline)
```bash
python tests/test_tiling.py        # the crop to whole patches
python tests/test_metrics.py       # fold scoring, reports, the loss plot
python tests/test_road_decoder.py  # the decoder + leave-one-scene-out (incl. a no-leak test)
python tests/test_pipeline.py      # prepare → infer → workbook end to end (tiny stand-in model)
python tests/test_aws_offline.py # S3 helpers against a fake client — no network
```
They need numpy, scipy, pillow, matplotlib, torch (CPU is fine), XlsxWriter and
openpyxl (the last only to read the workbook back). Real S3 access and real DINOv2 weights are
**not** covered; test those on the EC2 box.

## How to read the results
- Everything is counted in **pixels**: road vs labeled not-road. `OA` = share of the validation
  scene's labeled pixels called correctly; `AA` = mean of the two per-class recalls; precision /
  recall / F1 are macro-averaged over the two classes. Road is rare, so read AA / F1, not OA alone.
- Each scene's row is a validation score; the **MEAN row** of the workbook's `Overall` sheet is
  `mean ± std` across scenes, which is the number to report.
- Every scene has its **own** 3-channel PCA, so channel *k* of one scene is not the same spectral
  direction as channel *k* of another. The decoder's pixel branch therefore meets a domain shift on
  the validation scene; that is part of what leave-one-scene-out measures.
- Scores are **not comparable** with any earlier tile-level or patch-split runs (see `Old/`).
- The encoder sees the whole validation scene (its pixels, never its labels) as context, so scores are
  somewhat optimistic. Compare runs against each other rather than against an absolute bar.

## ARL Bitbucket mirror
This repo is the source of record. Push a mirror to ARL Bitbucket:
```bash
git remote add arl <ARL_BITBUCKET_URL>
git push arl master
```
Large artifacts (data/checkpoints/outputs) stay on S3, not in git.

## Getting the submodule after a fresh clone
```bash
git submodule update --init --recursive
```
