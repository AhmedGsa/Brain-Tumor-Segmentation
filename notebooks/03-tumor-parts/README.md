# 03 — Tumor parts (subregions)

Experiments for necrosis (1), edema (2), and enhancing core (4) via multimodal fusion.

| Notebook | Focus |
|----------|-------|
| `universeg-predict-parts-embed-diverse-multimodal.ipynb` | Baseline multimodal parts |
| `universeg-predict-parts-embed-diverse-multimodal-fusion-weights.ipynb` | Tuned per-modality fusion weights |
| `universeg-predict-parts-embed-diverse-region-aware.ipynb` | Region-aware support pooling |
| `universeg-predict-parts-embed-diverse-multimodal-wt-proxy-mask-resnet.ipynb` | WT-proxy query masking |
| `universeg-predict-parts-medsiglip-*.ipynb` | MedSigLIP embedding variants |
| `universeg-predict-parts-exclusive-max-fusion.ipynb` | Exclusive max fusion |
| `universeg-predict-parts-crf-fusion.ipynb` | CRF post-processing |

Production weights are in `configs/config-brats-submission.yaml`.
