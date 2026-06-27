# Legacy notebooks

Superseded experiments kept for reference. **Do not use for production.**

## Subfolders

| Folder | Contents |
|--------|----------|
| `cosine-support/` | Early WT support-selection variants (25D, 5ch, maxdist, case retrieval, …) |
| `whole-patient/` | Volume-level inference attempts (replaced by slice-based pipeline) |
| `generative/` | DreamBooth / LoRA side experiments (not in final pipeline) |
| `misc/` | Original `universeg-predict.ipynb`, threshold sweeps, allseq fusion |

## What replaced them

| Legacy | Current |
|--------|---------|
| `misc/universeg-predict.ipynb` | `04-submission/universeg-brats-submission.ipynb` |
| `cosine-support/universeg-predict-cosine-support*.ipynb` | `02-whole-tumor/universeg-predict-cosine-support-medsiglip-pool-cluster.ipynb` |
| `whole-patient/universeg-predict-whole-patient*.ipynb` | `01-data-prep/` + `03-tumor-parts/` slice pipeline |

Matching configs remain in `configs/config-cosine-support-*.yaml` and `configs/config-whole-patient*.yaml`.
