# Notebooks

Jupyter notebooks organized by pipeline stage and experimental approach.

## Folder structure

```
notebooks/
├── 01-data-prep/       # BraTS NIfTI → multimodal 2D slice archives
├── 02-whole-tumor/     # WT support selection (ResNet vs MedSigLIP)
├── 03-tumor-parts/     # Subregion experiments (necrosis, edema, enhancing)
├── 04-submission/      # Production submission pipelines
├── 05-evaluation/      # Metrics, GLI/Medullo eval, baselines
├── 06-analysis/        # Comparisons, visualization, radiomics
└── legacy/             # Superseded experiments (see legacy/README.md)
    ├── cosine-support/
    ├── whole-patient/
    ├── generative/
    └── misc/
```

## Recommended run order

| Step | Folder | Notebook |
|------|--------|----------|
| 1 | `01-data-prep/` | `brats-slice-pipeline-multimodal.ipynb` |
| 2 | `04-submission/` | `universeg-brats-submission.ipynb` ✅ |
| 3 | `05-evaluation/` | `universeg-final-evaluation-validation.ipynb` |

Full index: [docs/notebook-index.md](../docs/notebook-index.md).

## Conventions

- Run from the **repository root** (or import `ensure_repo_path.py` first).
- Each experiment notebook loads a YAML config from `configs/`.
- Outputs go to `output/`, `submission/`, or paths in the config (gitignored).

## Prerequisites

- Python env with `requirements.txt` installed
- `HF_TOKEN` for MedSigLIP notebooks
- `data/slices_{modality}/` — see [docs/data-layout.md](../docs/data-layout.md)
- `checkpoints/universeg_v1_nf64_ss64_STA.pt`

## By approach

| Folder | Approach |
|--------|----------|
| `01-data-prep` | Slice extraction, intensity normalization |
| `02-whole-tumor` | Cosine support retrieval + pool-cluster / embed-diverse (FLAIR WT) |
| `03-tumor-parts` | Multimodal ResNet/MedSigLIP parts, fusion weights, CRF, region-aware pooling |
| `04-submission` | Frozen end-to-end pipeline (matches webapp) |
| `05-evaluation` | Validation cohort Dice, GLI UMAP folds, nnU-Net comparison |
| `06-analysis` | Side-by-side approach comparison, submission overlays |
