# DINOv2 project — eodino pipeline

Patch-level classification of hyperspectral-derived PCA imagery with
[facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) (vendored
as a submodule under `external/dinov2`). The DINOv2 backbone stays **frozen**; a small
head (`mlp`, `logreg` or `kmeans`) is trained on a train share of the image patches and
scored on the held-out test patches.

## Two tracks

```
Track 1 (optional)   SSL pretraining on UNLABELED PCA tiles  ──►  new weights
                                                                     │
Track 2              frozen DINOv2 (Meta's weights, or Track 1's) ◄──┘
                       └─► 1 embedding per patch ─► train / test split (or CV folds)
                            ─► fit head on train patches ─► score on test patches
                            ─► metrics.json / metrics.png / split.json per scene
                            ─► ONE workbook per run  (<run>.xlsx, one sheet per benchmark;
                                         OA / AA / precision / recall / F1, each as mean ± std)
```

A **tile is one patch**: the `--patch-size` × `--patch-size` square (14 for the official
weights) that DINOv2 turns into one vector. Benchmark scenes are never resized — a few
border rows/columns are cropped so height and width divide by the patch size
(Salinas 512×217 → 504×210, 540 tiles, ~5% of pixels removed), and the pixels removed are
reported in the workbook.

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
| `REMOVED_CODE.txt` | Everything deleted in the tiling/`--split` cleanup, with reasons | yes |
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
memory grows with the scene's patch count; the largest scene (Houston18, ~7,000 patches) is
the one to watch on a 15 GB T4. SSL pretraining needs a larger GPU or a lower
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
# Meta's weights staged on disk (the ARL EC2 box is air-gapped), MLP head, 70:30 CV, no upload
bash scripts/run_benchmark.sh ots_mlp_ps14_v1 \
    --ckpt checkpoints/dinov2_vitl14_pretrain.pth --no-push

# Track 1 first: continue SSL on the unlabeled tiles, then score those weights
bash scripts/run_benchmark.sh ssl_mlp_ps14_v1 --ssl --ckpt checkpoints/dinov2_vitl14_pretrain.pth

# Track 1 from RANDOM weights (Meta's weights are never loaded), then score those weights
bash scripts/run_benchmark.sh scratch_mlp_ps14_v1 --scratch
```
Options: `--head mlp|logreg|kmeans`, `--split "TRAIN TEST CV"`, `--patch N`, `--seed N`,
`--ssl`, `--scratch`, `--no-push`, `--push-weights`.

`--scratch` trains the SSL model from random initialization (`pretrain_ssl.py --from-scratch`,
long schedule in `configs/ssl_scratch_vitl14.yaml`) and then scores it exactly like any other
checkpoint: backbone frozen, head trained on its patch embeddings. It cannot be combined with
`--ckpt`. Treat the result as a small-data experiment; compare it against Meta's weights and
against an untrained backbone before drawing conclusions. See the header of the script.

**Or step by step**
```bash
python scripts/sync_pca_tiles.py --local data/pca_tiles        # (S3) pull the unlabeled tiles
python scripts/prepare_hs_benchmarks.py --raw data/hs_raw --out data/hs_bench --patch-size 14
python scripts/infer.py --data data/hs_bench/Salinas/tiles --labels data/hs_bench/Salinas/labels \
    --checkpoint checkpoints/dinov2_vitl14_pretrain.pth --head mlp --split 70 30 1 --out outputs/salinas
python scripts/summarize_trial.py outputs/<run>                # -> outputs/<run>/<run>.xlsx
python scripts/push_results.py --local outputs/<run> --exclude "*.pth"   # (S3)
```
`--split TRAIN TEST CV`: the first two numbers are the patch ratio (`70 30`); `CV = 1` runs
cross-validation with `k = round(1 / test share)` folds (70:30 → 3), `CV = 0` does one split.
Ties in the rounding go to the test side.

**Smoke test the stack:** `python scripts/train_one_image.py`.

## Tests (offline)
```bash
python tests/test_tiling.py      # crop, per-patch labels, split, CV folds
python tests/test_metrics.py     # the three heads, fold scoring, report
python tests/test_pipeline.py    # prepare → infer → workbook end to end (tiny stand-in model)
python tests/test_aws_offline.py # S3 helpers against a fake client — no network
```
They need numpy, scikit-learn, scipy, pillow, matplotlib, torch (CPU is fine), XlsxWriter and
openpyxl (the last only to read the workbook back). Real S3 access and real DINOv2 weights are
**not** covered; test those on the EC2 box.

## How to read the results
- `OA` = share of test patches labeled correctly; `AA` = mean of the per-class recalls.
- A patch's label is the majority class of its labeled pixels (≥ 50% must be labeled), so
  mixed patches cap the reachable accuracy; `label_purity_mean` in the workbook shows how much.
- Scores are **not comparable** with the older per-tile Hungarian OA or the 518×518-resized runs.
- The encoder sees the whole scene (test patches' pixels, never their labels), and
  neighbouring patches look alike, so scores are somewhat optimistic. Compare runs against
  each other rather than against an absolute bar.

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
