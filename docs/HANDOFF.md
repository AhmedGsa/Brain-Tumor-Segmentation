# Handoff guide

This document is for the team continuing work on the UniverSeg BraTS segmentation project after the PFE graduation.

---

## Project summary

**Goal:** Few-shot glioma segmentation on BraTS-style multimodal MRI using a **frozen** UniverSeg checkpoint, with systematic support-slice selection and multimodal fusion for tumor subregions.

**Two main surfaces:**

| Surface | Path | Audience |
|---------|------|----------|
| **Web app** | `webapp/` | Clinicians / demo users — upload NIfTIs, view results |
| **Notebooks** | `notebooks/` | Researchers — reproduce experiments, tune configs, run evaluations |

The **frozen production pipeline** used by the web app matches `notebooks/04-submission/universeg-brats-submission.ipynb` and `configs/config-brats-submission.yaml` (WT via MedSigLIP on FLAIR; parts 1/2/4 via ResNet + fusion).

---

## First steps for a new developer

1. Read the root [README.md](../README.md).
2. Clone the repo and set up Python + Node environments.
3. Copy `.env.example` → `.env` and set `HF_TOKEN` (MedSigLIP). **Rotate any token that was ever committed to git history.**
4. Obtain or regenerate:
   - `checkpoints/universeg_v1_nf64_ss64_STA.pt`
   - `data/slices_{t1,t2,t1ce,flair}/` (see [data-layout.md](data-layout.md))
5. Start the web app locally to verify the stack works.
6. Skim [notebook-index.md](notebook-index.md) before running research notebooks.

---

## Repository conventions

### Configs

- One YAML per notebook in `configs/config-<notebook-name>.yaml`.
- Base defaults in `configs/config.yaml` (mostly legacy reference).
- **Runtime web app config:** `webapp/config.yaml` — production fusion weights, support case IDs, CORS.
- **Secrets:** never commit `HF_TOKEN`. Use `.env`, `huggingface-cli login`, or `hf_token: null` in YAML.

### Notebooks

- **Active notebooks** live under `notebooks/01-data-prep/` … `06-analysis/` by approach.
- **Superseded experiments** are in `notebooks/legacy/` — kept for reference, not maintained.
- Notebooks load configs via `universeg.predict_utils` — paths are relative to repo root.

### Python package

- `universeg/` — model architecture (upstream) + project extensions:
  - `predict_utils.py` — shared inference helpers (used by notebooks **and** webapp)
  - `final_eval_gli.py` — GLI evaluation + MedSigLIP builder
  - `validation.py`, `crf_utils.py` — evaluation / fusion utilities

### Scripts

- `scripts/build_*.py` — regenerate specific notebooks from templates. Run only if you intentionally want to overwrite notebook source.

---

## Web application architecture

```
Browser (Next.js :4001 / :44034)
    → FastAPI (:8000 / :44033)
        → SQLite (webapp/storage/jobs.db)
        → Filesystem (webapp/storage/jobs/{id}/)
        → SegmentationEngine (webapp/app/pipeline.py)
            → universeg/ + checkpoints/ + data/slices_*
```

Details: [deployment.md](deployment.md).

**Job lifecycle:** `queued` → `running` → `completed` | `failed`. Single-worker GPU queue. Interrupted jobs marked `failed` on API restart.

---

## Research pipeline architecture

```
BraTS NIfTI volumes
    → brats-slice-pipeline*.ipynb
    → data/slices_{modality}/*.npz
    → universeg-predict-*.ipynb (support selection + inference)
    → output/ or submission/ NIfTIs
    → universeg-final-evaluation-*.ipynb (metrics)
```

Diagrams: [diagrams/](diagrams/).

---

## Large files & git

The following are **gitignored for new commits** but may still exist in git history from the PFE period:

- `data/` — raw BraTS + derived slices
- `results/**/*.nii.gz` — submission & baseline NIfTIs (~400+ files)
- `checkpoints/*.pt` — model weights

For a lean clone, consider `git sparse-checkout` or storing artifacts on shared storage / a release asset. See [results/README.md](../results/README.md) and [checkpoints/README.md](../checkpoints/README.md).

---

## Known technical debt / future work

- **Notebook sprawl:** 29 active + 19 legacy notebooks; many explore superseded approaches. Canonical path is submission + webapp pipeline.
- **Config duplication:** `webapp/config.yaml` duplicates experiment settings — consider inheriting from `config-brats-submission.yaml`.
- **No HTTPS / reverse proxy** on current VPS deployment — HTTP on custom ports.
- **Single GPU worker** — no horizontal scaling for segmentation jobs.
- **HF token in git history** — rotate token and consider `git filter-repo` if repo is public.

---

## Thesis & documentation

Thesis materials: [thesis/](thesis/) — chapter drafts, figure HTML, table of contents aligned with this codebase.

Upstream UniverSeg paper README: [UPSTREAM_README.md](UPSTREAM_README.md).

---

## Contacts & context

This repo extends MIT UniverSeg (ICCV 2023) for a BraTS glioma PFE at [your institution]. Update this section with supervisor names and institutional links as needed.
