# DINOv2 project — eodino pipeline

Road detection on hyperspectral-derived PCA imagery with
[facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) (vendored
as a submodule under `external/dinov2`). Evaluation is **qualitative** ("road /
not-road" panels) — there are no labels.

## Pipeline

```
[elsewhere]   hyperspectral → INPUT PCA (bands→3ch) → tile /14   (separate codebase)
                 └─ publishes pre-tiled, DINOv2-ready PCA tiles ─► ARL GovCloud S3
[EC2 GPU]     sync tiles to instance disk ─┬─ Variant 1: DINOv2 ViT-L/14 off-the-shelf → panels
                                           └─ Variant 2: continued SSL pretrain → panels  (A/B compare)
```

This repo **consumes already-tiled PCA data** from an ARL S3 prefix — it does not
compute the input dimensionality reduction. Treat the PCA prefix as a datasource
we can pull from at any time. Code lives in `src/eodino/` (see
`src/eodino/README.md` for the module map).

The only PCA in this repo is the **feature PCA** (DINOv2 embeddings→3 comps for
viz, `feature_pca`) — distinct from the **input PCA** done upstream.

## Layout
| Path | Purpose | Tracked? |
|------|---------|----------|
| `external/dinov2/` | Upstream DINOv2 (submodule, pinned) | yes (ref) |
| `src/eodino/` | Pipeline code | yes |
| `scripts/` | EC2 entrypoints | yes |
| `configs/` | AWS + SSL configs | yes |
| `data/`, `checkpoints/`, `outputs/` | Tiles / weights / results | no (gitignored) |

## Environment
Runs in the `dinov2` conda env (Python 3.12). Install a CUDA 12.8+ PyTorch build,
then the rest:
```bash
git submodule update --init --recursive
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```
Compute runs on an **EC2 GPU instance** — "local dir" in the commands below means
that instance's scratch disk, not your laptop. A small dev GPU (e.g. RTX PRO
1000, 8 GB) can do Variant-1 inference on a few tiles; **SSL pretraining
(Variant 2) needs a larger EC2 GPU** (ViT-L SSL will OOM at 8 GB — lower
`train.batch_size_per_gpu` or scale up).

## Credentials
- **ARL (GovCloud):** standard boto3 chain or a named profile via
  `EODINO_ARL_PROFILE`. Bucket defaults to
  `s3://xmera-user-663684808208-us-gov-west-1-an/` (`us-gov-west-1`); the
  pre-tiled PCA source is the `pca_prefix` (`crh6108/pca_tiles/v1/`).
- All names/regions are overridable via env / `configs/aws.yaml`; no secrets in
  the repo.

## Run (on the EC2 run host)

**0. Smoke test the stack**
```bash
conda run -n dinov2 python scripts/train_one_image.py   # backbone loads + trains
```

**1. Pull the pre-tiled PCA dataset from ARL S3**
```bash
conda run -n dinov2 python scripts/sync_pca_tiles.py --local data/pca_tiles
# --list to inspect the source prefix without downloading
# --s3-prefix s3://.../crh6108/pca_tiles/vN to pull a different dataset version
```

**2. Variant 1 — off-the-shelf inference**
```bash
conda run -n dinov2 python scripts/infer.py \
    --data data/pca_tiles --model dinov2_vitl14 --source hub \
    --out outputs/offtheshelf --limit 20
# infer.py auto-syncs from the configured PCA prefix if --data is empty
```

**3. Variant 2 — continued SSL pretraining, then inference**
```bash
conda run -n dinov2 python scripts/pretrain_ssl.py \
    --tiles data/pca_tiles --fraction 0.3 --output outputs/ssl_vitl14 --gpus 1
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
