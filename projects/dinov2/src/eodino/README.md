# eodino — Earth-observation DINOv2

Maps each module to its pipeline stage. See `projects/dinov2/README.md` for the
runbook (AWS creds, EC2, commands).

```
ARL GovCloud S3  (pre-tiled, DINOv2-ready PCA tiles — produced elsewhere)
        │  pca_dataset.sync  ->  aws.sync_prefix   (mirror to EC2 disk)
        ▼
   PCA tiles ─ dataset.PCATileDataset (load_tile: npy/npz/png/tif -> uint8 HWC)
        │
        ├─ Variant 1: backbone(dinov2_vitl14, pretrained) ─┐
        └─ Variant 2: pretrain_ssl → checkpoint ───────────┤
                                                           ▼
                             backbone.patch_features (tokens)
                                                           │
                                        feature_pca: road_mask + overlay panels
```

Dimensionality reduction (hyperspectral bands → 3 channels) is NOT done here — a
separate body of code publishes the already-tiled PCA data to the ARL bucket.
This package only consumes it.

| Module | Stage | Key entry points |
|--------|-------|------------------|
| `aws.py` | Cloud I/O (ARL GovCloud) | `AwsConfig`, `sync_prefix`, `list_uris`, `download`, `upload` |
| `pca_dataset.py` | Resolve + sync the pre-tiled PCA source | `source_uri`, `sync`, `list_tiles` |
| `dataset.py` | Torch dataset over tiles | `PCATileDataset`, `load_tile`, `find_tiles`, `split` |
| `backbone.py` | DINOv2 ViT + features | `load_backbone`, `patch_features`, `grid_shape` |
| `feature_pca.py` | **FEATURE PCA** + qualitative road viz | `road_mask`, `to_overlay`, `save_panel` |
| `ssl_dataset.py` | Bridge tiles → upstream SSL | `register`, `make_dataset_class` |

## One PCA in this repo — do not conflate with the input reduction
- **INPUT PCA** (hyperspectral bands → 3 channels): done **outside** this repo;
  its output is the pre-tiled dataset we pull from ARL S3.
- **FEATURE PCA** (`feature_pca`): DINOv2 patch embeddings → 3 components, for
  road-structure visualization only. Optional diagnostic; the KMeans
  `road_mask` is the primary "road / not-road" deliverable.

## Conventions
- Tiles are `(H, W, 3)` uint8, already 14-divisible; container may be `.npy`,
  `.npz`, or an image (`.png`/`.jpg`/`.tif`). `load_tile` normalizes all of them.
- "Local dir" = the run host's disk (EC2 scratch), a cache of the S3 source.
- Cloud names/regions come from env / `configs/aws.yaml` — never hardcoded creds.
- Heavy deps (`torch`, `boto3`, `sklearn`, `PIL`) are imported lazily so
  pure-array code stays unit-testable.
