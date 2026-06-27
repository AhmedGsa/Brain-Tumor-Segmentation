# Scripts

Utility scripts for the UniverSeg BraTS project.

## Notebook generators (`build_*.py`)

Regenerate specific Jupyter notebooks from Python templates. **Warning:** overwrites the target `.ipynb` files.

| Script | Output notebook |
|--------|-----------------|
| `build_final_eval_notebook.py` | `05-evaluation/universeg-final-evaluation-gli-umap.ipynb` |
| `build_final_eval_validation_notebook.py` | `05-evaluation/universeg-final-evaluation-validation.ipynb` |
| `build_final_eval_validation_single_notebook.py` | `05-evaluation/universeg-final-evaluation-validation-single-case.ipynb` |
| `build_final_eval_medullo_notebook.py` | `05-evaluation/universeg-final-evaluation-medullo.ipynb` |
| `build_fusion_weights_notebook.py` | `03-tumor-parts/universeg-predict-parts-embed-diverse-multimodal-fusion-weights.ipynb` |
| `build_crf_fusion_notebook.py` | `03-tumor-parts/universeg-predict-parts-crf-fusion.ipynb` |
| `build_exclusive_max_notebook.py` | `03-tumor-parts/universeg-predict-parts-exclusive-max-fusion.ipynb` |
| `build_gli_tumor_core_dice_notebook.py` | `05-evaluation/universeg-gli-tumor-core-dice.ipynb` |
| `build_validation_to_synapse_notebook.py` | `05-evaluation/universeg-validation-output-to-synapse.ipynb` |

Only run if you intentionally need to refresh notebook structure from code.

## CLI

| Script | Purpose |
|--------|---------|
| `run_final_eval_gli.py` | Run GLI final evaluation from the command line |

## Repo helper

| File | Purpose |
|------|---------|
| `../ensure_repo_path.py` | Adds repo root to `sys.path` for notebooks |
