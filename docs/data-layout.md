# Data directory layout

The `data/` folder is **gitignored**. You must prepare it locally before running notebooks or the web app.

---

## Required for web app & submission pipeline

```
data/
├── slices_t1/          # 2D slice archives (.npz) per BraTS case
├── slices_t2/
├── slices_t1ce/
└── slices_flair/
```

Each modality folder contains per-case `.npz` files with image slices, masks, and metadata (`z_indices`, shapes, etc.).

**Produced by:** `notebooks/01-data-prep/brats-slice-pipeline-multimodal.ipynb`

**Support case IDs** used in production are listed in `webapp/config.yaml` and `configs/config-brats-submission.yaml`.

---

## Optional / experiment-specific

```
data/
├── slices/             # legacy single-modality layout (older notebooks)
├── raw/                # original BraTS NIfTI volumes (if kept locally)
└── medullo/            # Medullo dataset slices (final evaluation notebooks)
```

---

## Checkpoints

```
checkpoints/
└── universeg_v1_nf64_ss64_STA.pt
```

Download from the [upstream UniverSeg release](https://github.com/JJGO/UniverSeg/releases) or obtain from project storage.

---

## Experiment outputs (gitignored)

| Path | Contents |
|------|----------|
| `output/` | Per-notebook prediction outputs |
| `output_parts*/` | Part-specific experiment outputs |
| `submission/` | BraTS challenge submission NIfTIs |
| `submission_previews/` | PNG previews for visualization |

---

## Validating your setup

```bash
# From repo root
python -c "from pathlib import Path; p=Path('data/slices_flair'); print(f'FLAIR cases: {len(list(p.glob(\"*.npz\")))}')"
ls checkpoints/universeg_v1_nf64_ss64_STA.pt
```

The web app `/health` endpoint reports `support_cases` count once the API can read slice archives.
