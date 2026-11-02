"""
eodino — Earth-observation DINOv2.

Pipeline
--------
    ARL GovCloud S3 (or a local folder)  ── PCA images ──┐
                                                         ▼
    Track 1 (optional):  SSL pretraining on UNLABELED PCA tiles  ─► new weights
                                                         │
    Track 2:  frozen DINOv2 (Meta's weights, or Track 1's) ─► one embedding per patch
                ─► split patches train / test (or CV folds)
                ─► fit a small head (mlp | logreg | kmeans) on the train patches
                ─► score it on the test patches ─► metrics.json / metrics.png / workbook

A "tile" is one patch: the patch-size x patch-size square that DINOv2 turns into one
vector. Benchmark scenes are cropped (a few border rows/columns) to a whole number of
patches, never resized, and the pixels removed are reported.

Dimensionality reduction (hyperspectral bands -> 3 channels) happens either in a
SEPARATE body of code that publishes PCA tiles to the ARL bucket, or, for the HS
benchmark scenes, in scripts/prepare_hs_benchmarks.py. Everything here *consumes* those
images. Ground-truth labels (when present) are used only by the head.

The only other PCA in this repo is the FEATURE PCA — DINOv2 patch embeddings -> 3
components, for pictures only (see feature_pca).
"""

__all__ = [
    "aws",          # cloud I/O: ARL GovCloud S3 (pull images / push results)
    "pca_dataset",  # resolve + sync the PCA tile source prefix
    "tiling",       # crop to whole patches, per-patch labels, train/test split + CV folds
    "dataset",      # torch Dataset over the PCA tiles (native size, cropped)
    "backbone",     # load DINOv2 ViT + extract patch features
    "feature_pca",  # FEATURE PCA + KMeans picture panels
    "metrics",      # heads (mlp / logreg / kmeans), fold scoring, report
    "ssl_dataset",  # bridge PCA tiles into upstream DINOv2 SSL training
]
