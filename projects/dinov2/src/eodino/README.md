# eodino — Earth-observation DINOv2

Maps each module to its pipeline stage. See `projects/dinov2/README.md` for the
runbook (AWS creds, EC2, commands).

```
images (local folder, or ARL GovCloud S3 via pca_dataset.sync -> aws.sync_prefix)
        │
        ▼
   dataset.PCATileDataset      load_tile -> crop to a patch multiple (tiling.crop_box)
        │                      -> [0,1] -> ImageNet-normalize.  NO resize.
        │
        ├─ Track 1 (optional): scripts/pretrain_ssl.py (ssl_dataset bridge) -> new weights
        ▼
   backbone.load_backbone      Meta's weights, or --checkpoint     (frozen)
   backbone.patch_features     whole scene once -> 1 vector per patch
        │
        ├─ feature_pca         picture panels: [input | PCA overlay | KMeans mask]
        └─ road_decoder.loso_folds   LEAVE ONE SCENE OUT over the 13 road scenes: for each scene,
                                     train on the other 12 (patch tokens upsampled to pixels,
                                     fused with the pixels' spectral values, MLP(2) per pixel),
                                     score on the validation scene per PIXEL
              └─ metrics.score_fold / summarize_folds / save_report / save_loss_plot
                                     -> metrics.json, metrics.png, loss.png, road masks
```

Dimensionality reduction (hyperspectral bands → 3 channels) is NOT done by this package —
either a separate body of code publishes PCA tiles to the ARL bucket, or
`scripts/prepare_hs_benchmarks.py` makes them for the HS benchmark scenes.

| Module | Stage | Key entry points |
|--------|-------|------------------|
| `aws.py` | Cloud I/O (ARL GovCloud) | `AwsConfig`, `sync_prefix`, `download`, `upload_dir`, `files_to_push`, `resolve_labels` |
| `pca_dataset.py` | Resolve + sync the PCA tile source | `source_uri`, `sync`, `list_tiles` |
| `tiling.py` | Crop to whole patches | `crop_box`, `summarize_crops` |
| `dataset.py` | Torch dataset over images | `PCATileDataset`, `load_tile`, `find_tiles` |
| `backbone.py` | DINOv2 ViT + features | `load_backbone`, `patch_features`, `grid_shape`, `interp_pos_embed` |
| `feature_pca.py` | **FEATURE PCA** + picture panels | `road_mask`, `cluster_colormap`, `to_overlay`, `save_panel` |
| `metrics.py` | Fold scoring, reports | `score_fold`, `summarize_folds`, `MseAccumulator`, `save_report`, `save_loss_plot` |
| `road_decoder.py` | The road head: pixel-level upsampling decoder with spectral fusion, trained leave-one-scene-out | `RoadDecoder`, `SceneData`, `loso_folds`, `fold_summary`, `fit_decoder`, `predict_scene` |
| `roads.py` | Road subset file, binary road masks | `load_subset`, `pixel_road_masks`, `save_road_masks` |
| `ssl_dataset.py` | Bridge images → upstream SSL | `register`, `make_dataset_class` |

## One PCA in this repo — do not conflate with the input reduction
- **INPUT PCA** (hyperspectral bands → 3 channels): done **outside** this package.
- **FEATURE PCA** (`feature_pca`): DINOv2 patch embeddings → 3 components, for pictures
  only. The numbers in the report come from `metrics`, not from this.

## Conventions
- **Folds are scenes.** There is one fold per road benchmark: the decoder for fold *n* never sees
  scene *n*'s labels, pixels or statistics (tokens and pixels are standardized with the other
  scenes' numbers only). Old code for the random patch split and the sklearn heads is in `Old/`.
- A **tile is one patch** (`--patch-size` pixels square). Images are cropped (centered; the
  odd pixel goes to the bottom/right) so both sides divide by the patch size, and are never
  resized. The pixels removed are recorded (`tiling.Crop.to_dict`, `tiling.json`).
- Patch order everywhere is row-major over the (rows, cols) grid — the same order as
  DINOv2's patch tokens — so token `i` lines up with label `i` and split index `i`.
- Containers may be `.npy`, `.npz`, or an image (`.png`/`.jpg`/`.tif`); `load_tile`
  normalizes all of them to `(H, W, 3)` uint8.
- "Local dir" = the run host's disk (EC2 scratch), a cache of the S3 source.
- Cloud names/regions come from env / `configs/aws.yaml` — never hardcoded creds.
- Heavy deps (`torch`, `boto3`, `sklearn`, `PIL`) are imported lazily where possible so
  pure-array code (`tiling`) stays unit-testable.
