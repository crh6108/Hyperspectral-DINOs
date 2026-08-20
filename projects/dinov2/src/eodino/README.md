# eodino — Earth-observation DINOv2

Maps each module to its pipeline stage. See `projects/dinov2/README.md` for the
runbook (AWS creds, EC2, commands).

```
ORNL DAAC S3 (AVIRIS-NG .hdr/.bin)
        │  aws.download_earthdata
        ▼
   [INPUT PCA]  pca_dataset.run           StandardScaler + IncrementalPCA
        │       (bands → 3 channels)      -9999 mask, 2–98 pct → uint8
        │       tile AFTER pca, /14 tiles
        ▼
   PCA tiles ──► ARL GovCloud S3 (aws.upload)  +  pca_model.joblib + manifest.json
        │
        ├─ Variant 1: backbone(dinov2_vitl14, pretrained) ─┐
        └─ Variant 2: pretrain_ssl → checkpoint ───────────┤
                                                           ▼
                          dataset.PCATileDataset → backbone.patch_features
                                                           │
                                        feature_pca: road_mask + overlay panels
```

| Module | Stage | Key entry points |
|--------|-------|------------------|
| `aws.py` | Cloud I/O | `download_earthdata`, `upload`, `sync_prefix`, `AwsConfig` |
| `pca_dataset.py` | **INPUT PCA** (hyperspectral → 3ch) | `run`, `fit_scaler`, `fit_pca`, `transform_scene`, `tile` |
| `dataset.py` | Torch dataset over tiles | `PCATileDataset`, `split` |
| `backbone.py` | DINOv2 ViT + features | `load_backbone`, `patch_features`, `grid_shape` |
| `feature_pca.py` | **FEATURE PCA** + qualitative road viz | `road_mask`, `to_overlay`, `save_panel` |
| `ssl_dataset.py` | Bridge tiles → upstream SSL | `register`, `make_dataset_class` |

## Two PCAs — do not conflate
- **INPUT PCA** (`pca_dataset`): hyperspectral bands → 3 channels, one shared
  preprocessing step, produced once as a dataset on ARL S3.
- **FEATURE PCA** (`feature_pca`): DINOv2 patch embeddings → 3 components, for
  road-structure visualization only. Optional diagnostic; the KMeans
  `road_mask` is the primary "road / not-road" deliverable.

## Conventions
- Tiles are `(H, W, 3)` uint8 `.npy`; tile size divisible by 14 (default 518).
- Cloud names/regions come from env / `configs/aws.yaml` — never hardcoded creds.
- Heavy deps (`torch`, `earthaccess`, `boto3`, `spectral`, `sklearn`) are imported
  lazily so pure-array code stays unit-testable.
