# DINOv2 project — eodino pipeline

Road detection on AVIRIS-NG hyperspectral imagery with
[facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) (vendored
as a submodule under `external/dinov2`). Evaluation is **qualitative** ("road /
not-road" panels) — there are no labels.

## Pipeline

```
[EC2 ingest]  ORNL DAAC S3 (AVIRIS-NG .hdr/.bin)
                 └─ INPUT PCA (bands→3ch, IncrementalPCA) → tile /14 → ARL GovCloud S3
[EC2 GPU]     PCA tiles ─┬─ Variant 1: DINOv2 ViT-L/14 off-the-shelf → panels
                         └─ Variant 2: continued SSL pretrain → panels  (A/B compare)
```

Code lives in `src/eodino/` (see `src/eodino/README.md` for the module map).
Two distinct PCAs: **input PCA** (hyperspectral→3ch, `pca_dataset`) vs **feature
PCA** (DINOv2 embeddings→3 comps for viz, `feature_pca`).

## Layout
| Path | Purpose | Tracked? |
|------|---------|----------|
| `external/dinov2/` | Upstream DINOv2 (submodule, pinned) | yes (ref) |
| `src/eodino/` | Pipeline code | yes |
| `scripts/` | EC2 entrypoints | yes |
| `configs/` | AWS + SSL configs, granule list | yes |
| `data/`, `checkpoints/`, `outputs/` | Datasets / weights / results | no (gitignored) |

## Environment
Runs in the `dinov2` conda env (Python 3.12). Install a CUDA 12.8+ PyTorch build,
then the rest:
```bash
git submodule update --init --recursive
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```
Local dev GPU: NVIDIA RTX PRO 1000 (Blackwell, 8 GB) — fine for Variant-1
inference at small tile counts; **SSL pretraining (Variant 2) needs a larger EC2
GPU** (ViT-L SSL will OOM at 8 GB — lower `train.batch_size_per_gpu` or scale up).

## Credentials
- **Earthdata (read, ORNL DAAC):** `~/.netrc` entry for `urs.earthdata.nasa.gov`,
  or `EARTHDATA_USERNAME` / `EARTHDATA_PASSWORD`.
- **ARL (write, GovCloud):** standard boto3 chain or a named profile via
  `EODINO_ARL_PROFILE`. Destination defaults to
  `s3://xmera-user-663684808208-us-gov-west-1-an/crh6108/` (`us-gov-west-1`).
- All names are overridable via env / `configs/aws.yaml`; no secrets in the repo.
- Note: the ORNL bucket is in the AWS commercial partition (us-west-2); the
  GovCloud ingest host reaches it cross-partition over HTTPS.

## Run

**0. Smoke test the stack**
```bash
conda run -n dinov2 python scripts/train_one_image.py   # backbone loads + trains
```

**1. Build the input-PCA tile dataset (EC2 ingest)**
```bash
conda run -n dinov2 python scripts/build_pca_dataset.py \
    --granules configs/granules_v1.txt \
    --out s3://xmera-user-663684808208-us-gov-west-1-an/crh6108/pca_tiles/v1 \
    --tile-size 518
# needs local scratch for the granules (cubes can exceed 9 GB)
```

**2. Variant 1 — off-the-shelf inference**
```bash
conda run -n dinov2 python scripts/infer.py \
    --data data/pca_tiles --model dinov2_vitl14 --source hub \
    --out outputs/offtheshelf --limit 20
# or pull tiles from ARL first: --s3-prefix s3://.../crh6108/pca_tiles/v1
```

**3. Variant 2 — continued SSL pretraining, then inference**
```bash
conda run -n dinov2 python scripts/pretrain_ssl.py \
    --tiles data/pca_tiles/tiles --fraction 0.3 --output outputs/ssl_vitl14 --gpus 1
conda run -n dinov2 python scripts/infer.py \
    --data data/pca_tiles --model dinov2_vitl14 --source local \
    --checkpoint outputs/ssl_vitl14/eval/training_XXXX/teacher_checkpoint.pth \
    --out outputs/ssl --limit 20
```

Compare `outputs/offtheshelf/*.png` vs `outputs/ssl/*.png` — each panel is
`[input | feature-PCA overlay | road mask]`.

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
