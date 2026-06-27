"""Generate universeg-predict-parts-crf-fusion.ipynb"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "03-tumor-parts" / "universeg-predict-parts-crf-fusion.ipynb"


def code(s: str):
    return {
        "cell_type": "code",
        "metadata": {},
        "source": [line + "\n" for line in s.strip("\n").split("\n")],
        "outputs": [],
        "execution_count": None,
    }


def md(s: str):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in s.strip("\n").split("\n")],
    }


cells = [
    md(
        """# UniverSeg – Dense CRF post-processing (fused per-part predictions)

Refines probability maps from
`universeg-predict-parts-embed-diverse-multimodal-fusion-weights.ipynb` using a
**2D dense CRF** per slice (Gaussian smoothness + bilateral term on MRI).

Backend: pydensecrf (optional) or bilateral (OpenCV, default if compile fails).

Edit `configs/config-parts-crf-fusion.yaml` (`crf_backend: bilateral`), then run all cells."""
    ),
    code(
        """# 1. Configuration
import yaml
from pathlib import Path

for _d in (Path.cwd().resolve(), Path.cwd().resolve().parent):
    _p = _d / "ensure_repo_path.py"
    if _p.is_file():
        exec(compile(_p.read_text(encoding="utf-8"), str(_p), "exec"))
        break

from universeg.predict_utils import repo_root, resolve_config_paths, load_case, compute_dice

ROOT = repo_root()
CFG_PATH = ROOT / "configs" / "config-parts-crf-fusion.yaml"
with open(CFG_PATH) as f:
    config = yaml.safe_load(f)

resolve_config_paths(config, ROOT)

tumor_parts = [str(p) for p in config.get("tumor_parts", ["1", "2", "4"])]
part_image_modality = {str(k): str(v) for k, v in config.get("part_image_modality", {}).items()}
query_case_ids = list(config.get("query_patient_ids") or [])
slices_base = Path(config["slices_base"])
gt_modality = str(config.get("gt_modality", "flair"))
gt_slices_dir = slices_base / f"slices_{gt_modality}"
dice_threshold = float(config.get("dice_threshold", 0.5))

from universeg.crf_utils import resolve_crf_backend

crf_backend_req = str(config.get("crf_backend", "auto"))
crf_backend = resolve_crf_backend(crf_backend_req)

crf_params = {
    "backend": crf_backend,
    "n_iter": int(config.get("crf_n_iter", 5)),
    "gaussian_sxy": int(config.get("crf_gaussian_sxy", 3)),
    "gaussian_compat": int(config.get("crf_gaussian_compat", 3)),
    "bilateral_sxy": int(config.get("crf_bilateral_sxy", 60)),
    "bilateral_srgb": int(config.get("crf_bilateral_srgb", 5)),
    "bilateral_compat": int(config.get("crf_bilateral_compat", 10)),
    "unary_mix": float(config.get("crf_unary_mix", 0.35)),
}

part_names = {"1": "necrosis", "2": "edema", "4": "enhancing"}

pred_dir_cfg = config.get("predictions_dir")
if pred_dir_cfg:
    predictions_dir = Path(pred_dir_cfg)
else:
    fusion_base = Path(config["fusion_output_dir"])
    run_name = config.get("fusion_predictions_run")
    if run_name:
        predictions_dir = fusion_base / "history" / str(run_name)
    else:
        hist = sorted((fusion_base / "history").glob("*"), key=lambda p: p.stat().st_mtime)
        if not hist:
            raise FileNotFoundError(
                "Set predictions_dir or run fusion notebook with save_predictions: true."
            )
        predictions_dir = hist[-1]

if not predictions_dir.is_dir():
    raise FileNotFoundError(f"predictions_dir not found: {predictions_dir}")

print("CRF post-processing (fused predictions)")
print(f"  predictions_dir: {predictions_dir}")
print(f"  slices_base (GT/MRI): {slices_base}")
print(f"  dice_threshold: {dice_threshold}")
print(f"  crf_params: {crf_params}")
print(f"  query cases: {len(query_case_ids)}")"""
    ),
    code(
        """# 2. Load helpers + apply CRF per part / case
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

from universeg.crf_utils import crf_refine_volume_slices, pydensecrf_available

print(f"Using refinement backend: {crf_backend}")
if crf_backend == "bilateral":
    print("  (OpenCV joint bilateral — no pydensecrf required)")


def load_fused_part(qid, part):
    path = predictions_dir / f"{qid}_part{part}_fused_best.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}")
    data = np.load(path, allow_pickle=True)
    pred = np.asarray(data["pred_128"], dtype=np.float32)
    if "z_indices" in data:
        z = [int(x) for x in data["z_indices"]]
    else:
        z = list(range(pred.shape[2]))
    return pred, z


def load_images_aligned(qid, part, z_list):
    mod = part_image_modality.get(part, gt_modality)
    data = load_case(qid, slices_base / f"slices_{mod}")
    mask_key = f"masks_{part}"
    z_case = [int(x) for x in data["z_indices"]]
    z_to_j = {z: j for j, z in enumerate(z_case)}
    images, masks = [], []
    for z in z_list:
        j = z_to_j[z]
        images.append(np.asarray(data["images"][j], dtype=np.float32))
        masks.append(np.asarray(data[mask_key][j], dtype=np.float32))
    return images, masks


def align_fused_with_gt_z(qid, part):
    pred, z_pred = load_fused_part(qid, part)
    gt_data = load_case(qid, gt_slices_dir)
    ref_z = [int(x) for x in gt_data["z_indices"]]
    if z_pred == list(range(pred.shape[2])):
        n = min(len(ref_z), pred.shape[2])
        common_z = ref_z[:n]
        pred_al = pred[:, :, :n]
    else:
        z_to_j = {z: j for j, z in enumerate(z_pred)}
        common_z = [z for z in ref_z if z in z_to_j]
        pred_al = np.stack([pred[:, :, z_to_j[z]] for z in common_z], axis=-1)
    return pred_al, common_z


results_before = {p: {} for p in tumor_parts}
results_crf = {p: {} for p in tumor_parts}
dice_before = {p: {} for p in tumor_parts}
dice_crf = {p: {} for p in tumor_parts}

for part in tumor_parts:
    pname = part_names.get(part, part)
    print(f"\\n=== Part {part} ({pname}) ===")
    for qid in query_case_ids:
        print(f"  {qid}...", end=" ", flush=True)
        pred_al, common_z = align_fused_with_gt_z(qid, part)
        images, masks = load_images_aligned(qid, part, common_z)

        pred_crf = crf_refine_volume_slices(pred_al, images, crf_params=crf_params)

        entry_before = {
            "pred_128": pred_al,
            "masks": masks,
            "images": images,
            "z_indices": common_z,
            "has_gt": np.stack(masks).sum() > 0,
        }
        entry_crf = {**entry_before, "pred_128": pred_crf}

        results_before[part][qid] = entry_before
        results_crf[part][qid] = entry_crf
        dice_before[part][qid] = compute_dice({qid: entry_before}, threshold=dice_threshold)[qid]
        dice_crf[part][qid] = compute_dice({qid: entry_crf}, threshold=dice_threshold)[qid]
        db, da = dice_before[part][qid], dice_crf[part][qid]
        if db is not None and da is not None:
            print(f"done  |  Dice fused={db:.4f}  CRF={da:.4f}  ({da - db:+.4f})")
        else:
            print("done  |  Dice N/A (no GT)")

    vb = [v for v in dice_before[part].values() if v is not None]
    va = [v for v in dice_crf[part].values() if v is not None]
    if vb and va:
        print(f"  --- Part {part} summary ---")
        print(f"  Mean Dice (fused): {np.mean(vb):.4f}  std {np.std(vb):.4f}")
        print(f"  Mean Dice (CRF):   {np.mean(va):.4f}  std {np.std(va):.4f}  delta {np.mean(va)-np.mean(vb):+.4f}")"""
    ),
    code(
        """# 3. Dice scores — full table and global means
print("=" * 72)
print(f"DICE (threshold = {dice_threshold}) — fused vs CRF-refined")
print("=" * 72)

for p in tumor_parts:
    print(f"\\nPart {p} ({part_names[p]})")
    print(f"  {'case_id':<22} {'fused':>10} {'CRF':>10} {'delta':>10}")
    print("  " + "-" * 54)
    for qid in query_case_ids:
        b, a = dice_before[p].get(qid), dice_crf[p].get(qid)
        if b is not None and a is not None:
            print(f"  {qid:<22} {b:10.4f} {a:10.4f} {a - b:+10.4f}")
        else:
            print(f"  {qid:<22} {'N/A':>10} {'N/A':>10} {'':>10}")
    vb = [v for v in dice_before[p].values() if v is not None]
    va = [v for v in dice_crf[p].values() if v is not None]
    if vb and va:
        print(f"  {'MEAN':<22} {np.mean(vb):10.4f} {np.mean(va):10.4f} {np.mean(va)-np.mean(vb):+10.4f}")

print("\\n" + "=" * 72)
print("OVERALL (all parts, all cases with GT)")
all_b = [dice_before[p][q] for p in tumor_parts for q in query_case_ids if dice_before[p][q] is not None]
all_a = [dice_crf[p][q] for p in tumor_parts for q in query_case_ids if dice_crf[p][q] is not None]
if all_b and all_a:
    print(f"  Mean Dice fused: {np.mean(all_b):.4f}")
    print(f"  Mean Dice CRF:   {np.mean(all_a):.4f}  (delta {np.mean(all_a)-np.mean(all_b):+.4f})")
print("=" * 72)"""
    ),
    code(
        """# 4. Visualization (first 2 cases per part)
viz = config.get("viz_slice_indices", [0.5])
viz_list = [viz] if isinstance(viz, (int, float)) else list(viz)
sample_cases = query_case_ids[: min(2, len(query_case_ids))]

for part in tumor_parts:
    for qid in sample_cases:
        b = results_before[part][qid]
        c = results_crf[part][qid]
        n = b["pred_128"].shape[2]
        idxs = [int(f * (n - 1)) if 0 < f < 1 else min(int(f), n - 1) for f in viz_list]
        fig, axs = plt.subplots(len(idxs), 5, figsize=(14, 3 * len(idxs)))
        if len(idxs) == 1:
            axs = axs.reshape(1, -1)
        for row, si in enumerate(idxs):
            axs[row, 0].imshow(b["images"][si], cmap="gray")
            axs[row, 0].set_title("MRI")
            axs[row, 1].imshow(b["masks"][si], cmap="gray")
            axs[row, 1].set_title("GT")
            axs[row, 2].imshow(b["pred_128"][:, :, si], cmap="hot", vmin=0, vmax=1)
            axs[row, 2].set_title("Fused")
            axs[row, 3].imshow(c["pred_128"][:, :, si], cmap="hot", vmin=0, vmax=1)
            axs[row, 3].set_title("CRF")
            axs[row, 4].imshow(c["pred_128"][:, :, si] > dice_threshold, cmap="gray")
            axs[row, 4].set_title("CRF bin")
            for ax in axs[row]:
                ax.axis("off")
        plt.suptitle(f"{qid} part {part} ({part_names[part]}) — fused vs CRF")
        plt.tight_layout()
        plt.show()"""
    ),
    code(
        """# 5. Save CRF-refined predictions
from pathlib import Path
from datetime import datetime

base_out = Path(config.get("output_dir", "./output_parts_crf_fusion"))
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
out_dir = base_out / "history" / timestamp
out_dir.mkdir(parents=True, exist_ok=True)
print(f"Saving to {out_dir}")

if config.get("save_predictions", True):
    for part in tumor_parts:
        for qid, data in results_crf[part].items():
            np.savez_compressed(
                out_dir / f"{qid}_part{part}_fused_crf.npz",
                pred_128=data["pred_128"],
                z_indices=np.array(data["z_indices"]),
                part=int(part),
                source_predictions_dir=str(predictions_dir),
            )
    print("  Saved *_fused_crf.npz")

summary = out_dir / "dice_crf_summary.txt"
with open(summary, "w", encoding="utf-8") as f:
    f.write(f"source: {predictions_dir}\\n")
    f.write(f"crf_params: {crf_params}\\n\\n")
    for p in tumor_parts:
        vb = [x for x in dice_before[p].values() if x is not None]
        va = [x for x in dice_crf[p].values() if x is not None]
        f.write(f"Part {p} mean Dice before: {np.mean(vb):.4f}\\n")
        f.write(f"Part {p} mean Dice after:  {np.mean(va):.4f}\\n\\n")
    for qid in query_case_ids:
        f.write(f"{qid}\\n")
        for p in tumor_parts:
            f.write(
                f"  part {p}: {dice_before[p][qid]:.4f} -> {dice_crf[p][qid]:.4f}\\n"
            )
print(f"Summary: {summary}")

if config.get("save_comparison_image", False):
    for part in tumor_parts:
        for qid in query_case_ids[:5]:
            c = results_crf[part][qid]
            b = results_before[part][qid]
            si = c["pred_128"].shape[2] // 2
            fig, axs = plt.subplots(1, 4, figsize=(12, 3))
            axs[0].imshow(b["images"][si], cmap="gray")
            axs[1].imshow(b["pred_128"][:, :, si], cmap="hot", vmin=0, vmax=1)
            axs[2].imshow(c["pred_128"][:, :, si], cmap="hot", vmin=0, vmax=1)
            axs[3].imshow(c["masks"][si], cmap="gray")
            axs[0].set_title("MRI")
            axs[1].set_title("fused")
            axs[2].set_title("CRF")
            axs[3].set_title("GT")
            for ax in axs:
                ax.axis("off")
            plt.suptitle(f"{qid} part {part}")
            plt.tight_layout()
            safe = qid.replace("/", "_")
            fig.savefig(out_dir / f"crf_{part}_{safe}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
    print("  Comparison PNGs saved")"""
    ),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "cells": cells,
}
OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"Wrote {OUT}")
