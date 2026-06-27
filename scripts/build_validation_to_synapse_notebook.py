"""Generate notebooks/05-evaluation/universeg-validation-output-to-synapse.ipynb"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "05-evaluation" / "universeg-validation-output-to-synapse.ipynb"


def code(s):
    return {
        "cell_type": "code",
        "metadata": {},
        "source": [ln + "\n" for ln in s.strip().split("\n")],
        "outputs": [],
        "execution_count": None,
    }


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": [ln + "\n" for ln in s.strip().split("\n")]}


cells = [
    md("""# Validation outputs → Synapse submission NIfTIs

Converts NPZ predictions from `universeg-final-evaluation-validation.ipynb` into BraTS-style submission files:

1. Load `{case_id}_wt_fused.npz` and `{case_id}_part{1,2,4}_fused.npz` from the eval run folder
2. Reconstruct 3D probability volumes using `z_indices` / `original_shape` from validation slice NPZs
3. Read NIfTI **affine** from `test_data_dir`
4. Threshold whole tumour + fused parts, apply whole-tumour mask, merge with label priority
5. Write `{case_id}.nii.gz` under `submission_dir` (labels 1=NETC, 2=SNFH, 3=ET)

Edit `configs/config-validation-to-synapse.yaml` (especially `eval_run_dir`) then run all cells."""),

    code("""# 1. Configuration
import json
import yaml
from pathlib import Path

for _d in (Path.cwd().resolve(), Path.cwd().resolve().parent):
    _p = _d / "ensure_repo_path.py"
    if _p.is_file():
        exec(compile(_p.read_text(encoding="utf-8"), str(_p), "exec"))
        break

from universeg.predict_utils import repo_root, resolve_config_paths, load_case
from universeg.final_eval_gli import find_modality_nifti

ROOT = repo_root()
CFG_PATH = ROOT / "configs" / "config-validation-to-synapse.yaml"
with open(CFG_PATH) as f:
    config = yaml.safe_load(f)
resolve_config_paths(config, ROOT)

eval_run_dir = Path(config["eval_run_dir"])
if not eval_run_dir.is_absolute():
    eval_run_dir = (ROOT / config["eval_run_dir"]).resolve()
test_data_dir = Path(config["test_data_dir"])
validation_slices_base = Path(config["validation_slices_base"])
submission_dir = Path(config["submission_dir"])
submission_dir.mkdir(parents=True, exist_ok=True)

tumor_parts = [str(p) for p in config["tumor_parts"]]
label_remap = {str(k): int(v) for k, v in config["output_label_remap"].items()}
whole_thr = float(config.get("whole_threshold", 0.5))
part_thr = float(config.get("part_threshold", 0.5))
intersect_wt = bool(config.get("intersect_with_whole_tumor", True))
part_priority = [str(p) for p in config.get("part_priority", ["2", "1", "4"])]
affine_mod = str(config.get("affine_modality", "flair"))

part_weights = dict(config.get("part_fusion_weights", {}))
summary_path = eval_run_dir / "dice_summary.json"
if summary_path.is_file():
    with open(summary_path) as f:
        summary = json.load(f)
    if summary.get("part_weights"):
        part_weights = {str(p): {str(m): float(w) for m, w in v.items()} for p, v in summary["part_weights"].items()}

# Discover cases from saved WT NPZs.
case_ids = sorted(p.name.replace("_wt_fused.npz", "") for p in eval_run_dir.glob("*_wt_fused.npz"))
ids_file = eval_run_dir / "support_query_ids.txt"
if ids_file.is_file():
    lines = ids_file.read_text().splitlines()
    if "validation_query:" in lines:
        i = lines.index("validation_query:")
        file_ids = [ln.strip() for ln in lines[i + 1 :] if ln.strip()]
        case_ids = [c for c in file_ids if (eval_run_dir / f"{c}_wt_fused.npz").is_file()]

if not case_ids:
    hint = ""
    if eval_run_dir.is_dir():
        sample = sorted(p.name for p in eval_run_dir.iterdir())[:12]
        hint = f"\\nDirectory exists. Sample entries: {sample}"
    else:
        hint = f"\\nDirectory does not exist. ROOT={ROOT}"
    raise FileNotFoundError(
        f"No *_wt_fused.npz found under {eval_run_dir}.{hint}\\n"
        "Set eval_run_dir in configs/config-validation-to-synapse.yaml "
        "(absolute path recommended on the server)."
    )

print("Validation → Synapse conversion")
print(f"  eval_run_dir: {eval_run_dir}")
print(f"  test_data_dir: {test_data_dir}")
print(f"  validation_slices_base: {validation_slices_base}")
print(f"  submission_dir: {submission_dir}")
print(f"  cases: {len(case_ids)}")
print(f"  first: {case_ids[:5]}{' ...' if len(case_ids) > 5 else ''}")"""),

    code("""# 2. Helpers — 128x128 stack -> 3D volume, label assembly
import cv2
import numpy as np
import nibabel as nib


def common_z_indices(case_id, modalities):
    z_sets = []
    for mod in modalities:
        sdir = validation_slices_base / f"slices_{mod}"
        q = load_case(case_id, sdir)
        z_sets.append({int(z) for z in q["z_indices"]})
    return sorted(set.intersection(*z_sets))


def pred_128_to_volume(pred_128, z_indices, original_shape):
    h, w, _d = (int(x) for x in original_shape)
    pred_vol = np.zeros((h, w, int(original_shape[2])), dtype=np.float32)
    n = min(pred_128.shape[2], len(z_indices))
    for j in range(n):
        z = int(z_indices[j])
        pred_vol[:, :, z] = cv2.resize(pred_128[:, :, j], (w, h), interpolation=cv2.INTER_LINEAR)
    return pred_vol


def load_affine(case_id):
    case_dir = test_data_dir / case_id
    nii_path = find_modality_nifti(case_dir, affine_mod)
    if nii_path is None:
        raise FileNotFoundError(f"No {affine_mod} NIfTI for {case_id} under {case_dir}")
    return nib.load(str(nii_path)).affine.astype(np.float64)


def build_label_volume(wt_vol, parts_vol, orig_shape):
    label_vol = np.zeros(orig_shape, dtype=np.uint8)
    wt_bin = (wt_vol > whole_thr)

    write_order = list(part_priority)
    for p in tumor_parts:
        if p not in write_order:
            write_order.append(p)

    for p in write_order:
        if p not in parts_vol:
            continue
        bin_p = parts_vol[p] > part_thr
        if intersect_wt and wt_bin.any():
            bin_p = bin_p & wt_bin
        out_lab = label_remap.get(p, int(p))
        label_vol[bin_p] = out_lab
    return label_vol, wt_bin.astype(np.uint8)


print("Helpers ready.")"""),

    code("""# 3. Convert each case and write submission NIfTIs
import time

results = {}
errors = []

for i, cid in enumerate(case_ids):
    t0 = time.time()
    try:
        wt_npz = np.load(eval_run_dir / f"{cid}_wt_fused.npz")
        pred_wt_128 = wt_npz["pred_128"].astype(np.float32)

        flair_q = load_case(cid, validation_slices_base / f"slices_{affine_mod}")
        orig_shape = tuple(int(x) for x in flair_q["original_shape"])
        wt_z = [int(z) for z in flair_q["z_indices"]]
        affine = load_affine(cid)

        wt_vol = pred_128_to_volume(pred_wt_128, wt_z, orig_shape)

        parts_vol = {}
        for part in tumor_parts:
            p_path = eval_run_dir / f"{cid}_part{part}_fused.npz"
            if not p_path.is_file():
                print(f"  [warn] {cid}: missing {p_path.name}")
                continue
            pred_p_128 = np.load(p_path)["pred_128"].astype(np.float32)
            weights = part_weights.get(part, part_weights.get(str(part), {}))
            active_mods = [m for m, w in weights.items() if float(w) > 0]
            if not active_mods:
                active_mods = [affine_mod]
            z_common = common_z_indices(cid, active_mods)
            if pred_p_128.shape[2] != len(z_common):
                print(
                    f"  [warn] {cid} part {part}: pred depth {pred_p_128.shape[2]} "
                    f"!= common z {len(z_common)}; using min length"
                )
                n = min(pred_p_128.shape[2], len(z_common))
                pred_p_128 = pred_p_128[:, :, :n]
                z_common = z_common[:n]
            parts_vol[part] = pred_128_to_volume(pred_p_128, z_common, orig_shape)

        label_vol, wt_bin = build_label_volume(wt_vol, parts_vol, orig_shape)
        out_path = submission_dir / f"{cid}.nii.gz"
        nib.save(nib.Nifti1Image(label_vol.astype(np.uint8), affine), str(out_path))

        counts = ", ".join(f"{lab}:{int((label_vol == lab).sum())}" for lab in [0, 1, 2, 3, 4])
        results[cid] = {
            "out_path": str(out_path),
            "wt_voxels": int(wt_bin.sum()),
            "label_counts": counts,
        }
        if i % 10 == 0 or i == len(case_ids) - 1:
            print(f"  [{i+1}/{len(case_ids)}] {cid} -> {out_path.name}  ({counts})  {time.time()-t0:.1f}s")
    except Exception as exc:
        errors.append((cid, str(exc)))
        print(f"  [error] {cid}: {exc}")

print(f"\\nDone: {len(results)} saved, {len(errors)} errors")
if errors:
    print("Errors:")
    for cid, msg in errors[:10]:
        print(f"  {cid}: {msg}")

manifest = {
    "eval_run_dir": str(eval_run_dir),
    "submission_dir": str(submission_dir),
    "n_cases": len(results),
    "n_errors": len(errors),
    "cases": list(results.keys()),
    "errors": [{"case_id": c, "error": m} for c, m in errors],
}
with open(submission_dir / "submission_manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)
print(f"Manifest: {submission_dir / 'submission_manifest.json'}")"""),

    code("""# 4. Optional preview PNGs (FLAIR | WT bin | combined labels)
import matplotlib.pyplot as plt

if not config.get("save_preview_png", True):
    print("Preview PNGs disabled.")
else:
    preview_dir = submission_dir / "preview"
    preview_dir.mkdir(exist_ok=True)
    fracs = [float(x) for x in config.get("viz_slice_indices", [0.25, 0.5, 0.75])]

    for cid in list(results.keys())[: min(12, len(results))]:
        case_dir = test_data_dir / cid
        flair_path = find_modality_nifti(case_dir, affine_mod)
        if flair_path is None:
            continue
        flair = nib.load(str(flair_path)).get_fdata()
        label = nib.load(str(submission_dir / f"{cid}.nii.gz")).get_fdata()
        wt_npz = np.load(eval_run_dir / f"{cid}_wt_fused.npz")
        wt_q = load_case(cid, validation_slices_base / f"slices_{affine_mod}")
        wt_vol = pred_128_to_volume(
            wt_npz["pred_128"].astype(np.float32),
            [int(z) for z in wt_q["z_indices"]],
            tuple(int(x) for x in wt_q["original_shape"]),
        )
        wt_bin = (wt_vol > whole_thr).astype(np.float32)
        d = flair.shape[2]
        for frac in fracs:
            z = min(int(frac * d), d - 1)
            fig, axs = plt.subplots(1, 3, figsize=(10, 3.5))
            axs[0].imshow(flair[:, :, z].T, cmap="gray", origin="lower")
            axs[0].set_title("FLAIR")
            axs[1].imshow(wt_bin[:, :, z].T, cmap="gray", origin="lower")
            axs[1].set_title("WT bin")
            axs[2].imshow(label[:, :, z].T, cmap="tab10", vmin=0, vmax=4, origin="lower")
            axs[2].set_title("Submission labels")
            for ax in axs:
                ax.axis("off")
            plt.suptitle(f"{cid} z={z}")
            fig.savefig(preview_dir / f"{cid}_z{z}.png", dpi=110, bbox_inches="tight")
            plt.close(fig)

    print(f"Preview images: {preview_dir}")"""),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "cells": cells,
}
OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"Wrote {OUT}")
