"""
eodino — Earth-observation DINOv2.

Pipeline
--------
    granule list ──► [EC2] NASA Earthdata S3 (hyperspectral granules)
                          │  input PCA  (your existing code, as reference)
                          ▼
                     PCA dataset ──► ARL S3 ──┬─► variant 1: off-the-shelf inference
                                              └─► variant 2: SSL pretrain (EC2) → inference

Both variants consume the SAME PCA dataset. Road detection is the downstream
task, evaluated qualitatively (no labels) via feature-PCA overlays.

Two unrelated PCAs — do not conflate:
  - INPUT PCA   : hyperspectral bands -> 3 channels. One shared preprocessing
                  step, produced once as a dataset on ARL S3 (see pca_dataset).
  - FEATURE PCA : DINOv2 patch embeddings -> 3 components, for road-structure
                  visualization only (see feature_pca).
"""

__all__ = [
    "aws",          # cloud I/O: ORNL DAAC (read) + ARL GovCloud (write)
    "pca_dataset",  # INPUT PCA: AVIRIS bands -> 3-channel tile dataset
    "dataset",      # torch Dataset over the PCA tiles
    "backbone",     # load DINOv2 ViT + extract patch features
    "feature_pca",  # FEATURE PCA + road/not-road qualitative panels
    "ssl_dataset",  # bridge PCA tiles into upstream DINOv2 SSL training
]
