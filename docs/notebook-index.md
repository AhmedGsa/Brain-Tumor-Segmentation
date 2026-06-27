# Notebook index

Notebooks are grouped by approach under `notebooks/`. Each experiment typically loads `configs/config-<name>.yaml`.

---

## `01-data-prep/` — Data preparation

| Notebook | Config | Notes |
|----------|--------|-------|
| `brats-slice-pipeline.ipynb` | — | Single-modality slice extraction |
| `brats-slice-pipeline-multimodal.ipynb` | — | **Primary** multimodal pipeline |
| `normalize-slices-pipeline.ipynb` | — | Intensity normalization |

---

## `02-whole-tumor/` — Whole tumor support selection

| Notebook | Config | Embedding |
|----------|--------|-----------|
| `universeg-predict-cosine-support-embed-diverse-pool-cluster.ipynb` | `config-cosine-support-embed-diverse.yaml` | ResNet + embed-diverse + pool-cluster |
| `universeg-predict-cosine-support-medsiglip-pool-cluster.ipynb` | `config-cosine-support-medsiglip-pool-cluster.yaml` | **MedSigLIP** + pool-cluster (production WT) |

---

## `03-tumor-parts/` — Tumor subregion experiments

| Notebook | Config | Focus |
|----------|--------|-------|
| `universeg-predict-parts-embed-diverse-multimodal.ipynb` | `config-parts-embed-diverse-multimodal.yaml` | Baseline multimodal parts |
| `universeg-predict-parts-embed-diverse-multimodal-fusion-weights.ipynb` | `config-parts-embed-diverse-multimodal-fusion-weights.yaml` | Tuned fusion weights |
| `universeg-predict-parts-embed-diverse-multimodal-necrosis-t1t2-stack.ipynb` | `config-parts-embed-diverse-multimodal-necrosis-t1t2-stack.yaml` | Necrosis T1+T2 stack |
| `universeg-predict-parts-embed-diverse-multimodal-wt-proxy-mask-resnet.ipynb` | `config-parts-embed-diverse-multimodal-wt-proxy-resnet.yaml` | WT-proxy query masking |
| `universeg-predict-parts-embed-diverse-region-aware.ipynb` | `config-parts-embed-diverse-region-aware.yaml` | Region-aware support pooling |
| `universeg-predict-parts-medsiglip-embed-diverse.ipynb` | `config-parts-medsiglip-embed-diverse.yaml` | MedSigLIP parts |
| `universeg-predict-parts-medsiglip-pool-cluster.ipynb` | `config-parts-medsiglip-pool-cluster.yaml` | MedSigLIP + pool-cluster |
| `universeg-predict-parts-exclusive-max-fusion.ipynb` | `config-parts-exclusive-max-fusion.yaml` | Exclusive max fusion |
| `universeg-predict-parts-crf-fusion.ipynb` | `config-parts-crf-fusion.yaml` | CRF post-fusion |

---

## `04-submission/` — Production pipelines

| Notebook | Config | Notes |
|----------|--------|-------|
| `universeg-brats-submission.ipynb` ✅ | `config-brats-submission.yaml` | **Frozen pipeline** — matches webapp |
| `universeg-brats-submission-whole-medsiglip.ipynb` | `config-brats-submission-whole-medsiglip.yaml` | WT-only variant |
| `universeg-end-to-end-clean.ipynb` | — | Clean walkthrough |

---

## `05-evaluation/` — Evaluation & baselines

| Notebook | Config |
|----------|--------|
| `universeg-final-evaluation-validation.ipynb` | `config-final-evaluation-validation.yaml` |
| `universeg-final-evaluation-validation-single-case.ipynb` | `config-final-evaluation-validation-single.yaml` |
| `universeg-final-evaluation-gli-umap.ipynb` | `config-final-evaluation-gli.yaml` |
| `universeg-final-evaluation-medullo.ipynb` | `config-final-evaluation-medullo.yaml` |
| `universeg-gli-tumor-core-dice.ipynb` | `config-gli-tumor-core-dice.yaml` |
| `universeg-validation-output-to-synapse.ipynb` | `config-validation-to-synapse.yaml` |
| `evaluate-wt-submission-vs-nnunet-gt.ipynb` | — |

---

## `06-analysis/` — Comparison & visualization

| Notebook | Purpose |
|----------|---------|
| `universeg-compare-cosine-approaches.ipynb` | Compare WT support strategies |
| `universeg-compare-parts-approaches.ipynb` | Compare parts strategies |
| `visualize-submission-predictions.ipynb` | Submission overlays |
| `visualize-legacy-vs-current-scores.ipynb` | Score comparison |
| `extract-tumor-biomarkers-radiomics.ipynb` | Radiomics |

---

## `legacy/` — Archived experiments

| Subfolder | Notebooks |
|-----------|-----------|
| `cosine-support/` | 9 early WT variants |
| `whole-patient/` | 3 volume-level experiments |
| `generative/` | DreamBooth / LoRA |
| `misc/` | Original predict, threshold sweep, allseq fusion |

See [notebooks/legacy/README.md](../notebooks/legacy/README.md).

---

## Recommended path (new team)

```
01-data-prep/brats-slice-pipeline-multimodal.ipynb
    → 04-submission/universeg-brats-submission.ipynb
    → 05-evaluation/universeg-final-evaluation-validation.ipynb
    → webapp/ (demo UI)
```

---

## Notebook generators (`scripts/build_*.py`)

Regenerate notebooks into their approach folder — see [scripts/README.md](../scripts/README.md).
