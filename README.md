# UniverSeg — BraTS glioma segmentation (PFE project)

Few-shot brain tumor segmentation built on the [MIT UniverSeg](docs/UPSTREAM_README.md) foundation. This repository contains the **research pipeline** (Jupyter notebooks + YAML configs), the **Python package** (`universeg/`), and a **production web application** (`webapp/`) for clinical-style uploads and visualization.

**Handoff guide:** start with [docs/HANDOFF.md](docs/HANDOFF.md).

---

## What this project does

1. **Prepare data** — convert BraTS multimodal NIfTI volumes into 2D slice archives (`data/slices_{modality}/`).
2. **Select support slices** — embedding-based retrieval (ResNet or MedSigLIP) with diversity / clustering strategies.
3. **Run UniverSeg** — frozen checkpoint, few-shot inference per query case.
4. **Fuse subregions** — necrosis, edema, enhancing core via weighted multimodal fusion.
5. **Submit & evaluate** — BraTS-style NIfTI outputs, Dice metrics, comparison with nnU-Net baselines.
6. **Serve via web UI** — upload T1/T2/T1ce/FLAIR, track jobs, view slices, download results.

---

## Repository layout

```
├── universeg/          # Core Python package (model + inference utilities)
├── webapp/             # FastAPI API + Next.js frontend
├── notebooks/          # Notebooks by approach (01-data-prep … 06-analysis, legacy/)
├── configs/            # YAML configs — one per notebook (see configs/README.md)
├── scripts/            # Notebook generators + CLI helpers
├── checkpoints/        # UniverSeg weights (see checkpoints/README.md)
├── results/            # Submission outputs & baseline predictions
├── data/               # Local only (gitignored) — BraTS slices & raw volumes
└── docs/               # Thesis, deployment, handoff documentation
```

---

## Quick start

### 1. Environment

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
pip install -r webapp/requirements.txt
pip install sentencepiece     # required for MedSigLIP
cp .env.example .env          # set HF_TOKEN for MedSigLIP
```

### 2. Required artifacts (not in git)

| Path | Description |
|------|-------------|
| `checkpoints/universeg_v1_nf64_ss64_STA.pt` | Frozen UniverSeg weights |
| `data/slices_{t1,t2,t1ce,flair}/` | Support & query slice archives |
| `HF_TOKEN` | Hugging Face token for `google/medsiglip-448` |

See [docs/data-layout.md](docs/data-layout.md) for the full data directory structure.

### 3. Web application (recommended entry point for demos)

```bash
# Terminal 1 — API
cd webapp
uvicorn app.main:app --host 0.0.0.0 --port 8000

# Terminal 2 — frontend
cd webapp/frontend
cp .env.local.example .env.local
npm install && npm run dev
```

Open http://localhost:4001. API docs: http://localhost:8000/docs.

Production deployment: [docs/deployment.md](docs/deployment.md).

### 4. Notebooks (research / reproduction)

Canonical run order is documented in [docs/notebook-index.md](docs/notebook-index.md).

Typical flow:

1. `notebooks/01-data-prep/brats-slice-pipeline-multimodal.ipynb`
2. `notebooks/04-submission/universeg-brats-submission.ipynb` (frozen production pipeline)
3. `notebooks/05-evaluation/universeg-final-evaluation-validation.ipynb`

Each notebook loads a matching config from `configs/`.

---

## Key documentation

| Document | Contents |
|----------|----------|
| [docs/HANDOFF.md](docs/HANDOFF.md) | Full handoff guide for the next team |
| [docs/notebook-index.md](docs/notebook-index.md) | Notebook ↔ config mapping |
| [docs/data-layout.md](docs/data-layout.md) | Required data directories |
| [docs/deployment.md](docs/deployment.md) | VPS / production architecture |
| [docs/thesis/thesis-table-of-contents.md](docs/thesis/thesis-table-of-contents.md) | Thesis outline aligned with this repo |
| [webapp/README.md](webapp/README.md) | API reference |
| [webapp/frontend/README.md](webapp/frontend/README.md) | Frontend setup |

---

## Licenses

- Upstream UniverSeg code: MIT — see [LICENSE](LICENSE) and [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md).
- Model weights: separate license — see [LICENSE-model](LICENSE-model).

---

## Citation (upstream UniverSeg)

```bibtex
@inproceedings{butoi2023universeg,
  title={UniverSeg: Universal Medical Image Segmentation},
  author={Butoi, Victor Ion and Gonzalez Ortiz, Jose Javier and Ma, Tianyu and Sabuncu, Mert R and Guttag, John and Dalca, Adrian V},
  booktitle={ICCV},
  year={2023}
}
```
