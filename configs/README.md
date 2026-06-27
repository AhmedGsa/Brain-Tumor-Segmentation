# Configs

YAML configuration files for experiment notebooks and the web application.

## Naming convention

```
configs/config-<notebook-name-without-prefix>.yaml
```

Example: `notebooks/04-submission/universeg-brats-submission.ipynb` → `configs/config-brats-submission.yaml`

## Key configs

| Config | Used by |
|--------|---------|
| `config-brats-submission.yaml` | **Canonical** submission pipeline + aligned with webapp |
| `config-brats-submission-whole-medsiglip.yaml` | WT-only MedSigLIP submission |
| `config-final-evaluation-validation.yaml` | Validation-set evaluation |
| `webapp/config.yaml` | FastAPI runtime (separate from experiment configs) |

## Secrets

MedSigLIP requires a Hugging Face token. Set via:

```bash
export HF_TOKEN=hf_...
# or: huggingface-cli login
```

YAML files use `hf_token: null` — do not commit real tokens.

## Full mapping

See [docs/notebook-index.md](../docs/notebook-index.md).

## Other files

| File | Purpose |
|------|---------|
| `config.yaml` | Base defaults (partially stale) |
| `brats2023-gli-umap-folds.json` | GLI UMAP fold assignments |
