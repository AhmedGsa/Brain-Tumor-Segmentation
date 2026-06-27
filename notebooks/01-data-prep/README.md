# 01 — Data preparation

Convert BraTS NIfTI volumes into 2D `.npz` slice archives under `data/slices_{modality}/`.

| Notebook | Purpose |
|----------|---------|
| `brats-slice-pipeline-multimodal.ipynb` | **Start here** — multimodal slice extraction |
| `brats-slice-pipeline.ipynb` | Single-modality variant |
| `normalize-slices-pipeline.ipynb` | Intensity normalization pass |
