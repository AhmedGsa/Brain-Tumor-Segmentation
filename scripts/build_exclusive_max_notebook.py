"""Generate universeg-predict-parts-exclusive-max-fusion.ipynb"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "03-tumor-parts" / "universeg-predict-parts-exclusive-max-fusion.ipynb"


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
        """# UniverSeg – Exclusive per-part labels (max-probability winner)

Loads **fused** per-part probability maps from
`universeg-predict-parts-embed-diverse-multimodal-fusion-weights.ipynb` and enforces:

> Each pixel is assigned to **at most one** tumour part — the part with the **highest** predicted probability. Other parts are set to zero at that pixel.

Example: necrosis = 0.8, ET = 0.7 → pixel kept for necrosis only.

Edit `configs/config-parts-exclusive-max-fusion.yaml`, then run all cells."""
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
CFG_PATH = ROOT / "configs" / "config-parts-exclusive-max-fusion.yaml"
with open(CFG_PATH) as f:
    config = yaml.safe_load(f)

resolve_config_paths(config, ROOT)

tumor_parts = [str(p) for p in config.get("tumor_parts", ["1", "2", "4"])]
part_order = [str(p) for p in config.get("part_order", tumor_parts)]
if part_order != tumor_parts and set(part_order) != set(tumor_parts):
    raise ValueError("part_order must be a permutation of tumor_parts")

query_case_ids = list(config.get("query_patient_ids") or config.get("query_case_ids") or [])
if not query_case_ids:
    raise ValueError("Config needs query_patient_ids")

slices_base = Path(config["slices_base"])
gt_modality = str(config.get("gt_modality", "flair"))
gt_slices_dir = slices_base / f"slices_{gt_modality}"
min_winner_prob = float(config.get("min_winner_prob", 0.0))
dice_threshold = float(config.get("dice_threshold", 0.5))

part_names = {"1": "necrosis", "2": "edema", "4": "enhancing"}
part_to_channel = {p: i for i, p in enumerate(part_order)}

fusion_base = Path(config["fusion_output_dir"])
run_name = config.get("fusion_predictions_run")
if run_name:
    predictions_dir = fusion_base / "history" / str(run_name)
else:
    hist = sorted((fusion_base / "history").glob("*"), key=lambda p: p.stat().st_mtime)
    if not hist:
        raise FileNotFoundError(
            f"No runs under {fusion_base / 'history'}. "
            "Run the fusion-weights notebook with save_predictions: true first."
        )
    predictions_dir = hist[-1]

if not predictions_dir.is_dir():
    raise FileNotFoundError(f"Predictions folder not found: {predictions_dir}")

print("Exclusive max-probability post-processing")
print(f"  predictions_dir: {predictions_dir}")
print(f"  part_order (argmax): {part_order}")
print(f"  min_winner_prob: {min_winner_prob}")
print(f"  query cases: {len(query_case_ids)}")
print(f"  GT masks from: {gt_slices_dir}")"""
    ),
    code(
        """# 2. Load fused predictions, apply winner-take-all exclusivity, compute Dice
import numpy as np
import cv2
from datetime import datetime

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


def align_part_preds(qid, parts):
    # Load and align pred_128 to common z_indices across parts.
    loaded = {}
    for p in parts:
        loaded[p] = load_fused_part(qid, p)
    z_sets = [set(loaded[p][1]) for p in parts]
    common_z = sorted(set.intersection(*z_sets))
    if not common_z:
        raise ValueError(f"{qid}: no common z_indices across parts")
    aligned = {}
    for p in parts:
        pred, z_list = loaded[p]
        z_to_j = {z: j for j, z in enumerate(z_list)}
        aligned[p] = np.stack([pred[:, :, z_to_j[z]] for z in common_z], axis=-1)
    return common_z, aligned


def apply_exclusive_max(aligned_probs, parts, min_prob=0.0):
    # aligned_probs[part] -> (H, W, Z). Winner-take-all per pixel.
    stack = np.stack([aligned_probs[p] for p in parts], axis=0).astype(np.float32)
    winner = np.argmax(stack, axis=0)
    max_prob = stack.max(axis=0)
    if min_prob > 0:
        winner = np.where(max_prob >= min_prob, winner, -1)

    exclusive_prob = {}
    exclusive_bin = {}
    for i, p in enumerate(parts):
        win_mask = winner == i
        exclusive_prob[p] = np.where(win_mask, aligned_probs[p], 0.0).astype(np.float32)
        exclusive_bin[p] = win_mask.astype(np.float32)
    return exclusive_prob, exclusive_bin, winner, max_prob


def load_gt_masks_aligned(qid, common_z, parts):
    data = load_case(qid, gt_slices_dir)
    z_list = [int(x) for x in data["z_indices"]]
    z_to_j = {z: j for j, z in enumerate(z_list)}
    gt = {}
    for p in parts:
        key = f"masks_{p}"
        if key not in data:
            raise KeyError(f"{qid} missing {key} in {gt_slices_dir}")
        masks = data[key]
        gt[p] = [np.asarray(masks[z_to_j[z]], dtype=np.float32) for z in common_z]
    return gt


def dice_binary_pred_gt(pred_bin, gt_stack, threshold=0.5):
    pred = (pred_bin > threshold).astype(np.float32)
    gt = (np.stack(gt_stack, axis=-1) > 0).astype(np.float32)
    inter = (pred * gt).sum()
    return float(2 * inter / (pred.sum() + gt.sum() + 1e-8))


# --- main loop ---
fused_before = {p: {} for p in part_order}
exclusive_prob = {p: {} for p in part_order}
exclusive_bin = {p: {} for p in part_order}
combined_labels = {}
meta_per_case = {}

dice_before = {p: {} for p in part_order}
dice_after_prob = {p: {} for p in part_order}
dice_after_bin = {p: {} for p in part_order}

for qid in query_case_ids:
    print(f"{qid}...", end=" ", flush=True)
    common_z, aligned = align_part_preds(qid, part_order)
    gt = load_gt_masks_aligned(qid, common_z, part_order)

    ex_prob, ex_bin, winner, max_prob = apply_exclusive_max(
        aligned, part_order, min_prob=min_winner_prob
    )

    label_vol = np.zeros(aligned[part_order[0]].shape, dtype=np.float32)
    for p in part_order:
        fused_before[p][qid] = {
            "pred_128": aligned[p],
            "masks": gt[p],
            "z_indices": common_z,
            "has_gt": np.stack(gt[p]).sum() > 0,
        }
        exclusive_prob[p][qid] = {
            "pred_128": ex_prob[p],
            "masks": gt[p],
            "z_indices": common_z,
            "has_gt": fused_before[p][qid]["has_gt"],
        }
        exclusive_bin[p][qid] = {
            "pred_128": ex_bin[p],
            "masks": gt[p],
            "z_indices": common_z,
            "has_gt": fused_before[p][qid]["has_gt"],
        }
        label_vol[ex_bin[p] > 0.5] = float(p)

        db = compute_dice({qid: fused_before[p][qid]}, threshold=dice_threshold)[qid]
        da_p = compute_dice({qid: exclusive_prob[p][qid]}, threshold=dice_threshold)[qid]
        da_b = compute_dice({qid: exclusive_bin[p][qid]}, threshold=dice_threshold)[qid]
        dice_before[p][qid] = db
        dice_after_prob[p][qid] = da_p
        dice_after_bin[p][qid] = da_b

    combined_labels[qid] = label_vol
    stack = np.stack([aligned[p] for p in part_order], axis=0)
    multi_before = np.sum((stack > dice_threshold).astype(np.int32), axis=0) > 1
    n_multi_before = int(multi_before.sum())
    meta_per_case[qid] = {
        "common_z": common_z,
        "n_slices": len(common_z),
        "n_overlap_pixels_before": n_multi_before,
    }
    print(f"done (overlap voxels before fix: {n_multi_before})")

print("\\n=== Mean Dice per part (before exclusivity, fused probs) ===")
for p in part_order:
    vals = [v for v in dice_before[p].values() if v is not None]
    m = np.mean(vals) if vals else float("nan")
    print(f"  Part {p} ({part_names[p]}): {m:.4f}")

print("\\n=== Mean Dice per part (after exclusivity, winner prob kept) ===")
for p in part_order:
    vals = [v for v in dice_after_prob[p].values() if v is not None]
    m = np.mean(vals) if vals else float("nan")
    print(f"  Part {p} ({part_names[p]}): {m:.4f}")

print("\\n=== Mean Dice per part (after exclusivity, binary winner mask) ===")
for p in part_order:
    vals = [v for v in dice_after_bin[p].values() if v is not None]
    m = np.mean(vals) if vals else float("nan")
    print(f"  Part {p} ({part_names[p]}): {m:.4f}")"""
    ),
    code(
        """# 3. Per-case Dice table
print(f"{'case_id':<22} {'overlap':>8}", end="")
for p in part_order:
    print(f"  {part_names[p][:6]+'_bef':>12} {part_names[p][:6]+'_exc':>12}", end="")
print()
print("-" * (22 + 8 + 26 * len(part_order)))

for qid in query_case_ids:
    ov = meta_per_case[qid]["n_overlap_pixels_before"]
    print(f"{qid:<22} {ov:8d}", end="")
    for p in part_order:
        b = dice_before[p].get(qid)
        a = dice_after_bin[p].get(qid)
        print(f"  {b:12.4f} {a:12.4f}" if b is not None and a is not None else f"  {'N/A':>12} {'N/A':>12}", end="")
    print()

mean_ov = np.mean([meta_per_case[q]["n_overlap_pixels_before"] for q in query_case_ids])
print(f"\\nMean overlap pixels (>{dice_threshold} in more than one part, before fix): {mean_ov:.1f}")"""
    ),
    code(
        """# 4. Visualization (sample cases)
import matplotlib.pyplot as plt
import numpy as np

viz = config.get("viz_slice_indices", [0.25, 0.5, 0.75])
viz_list = [viz] if isinstance(viz, (int, float)) else list(viz)
sample_cases = query_case_ids[: min(3, len(query_case_ids))]

for qid in sample_cases:
    n_slices = exclusive_bin[part_order[0]][qid]["pred_128"].shape[2]
    idxs = []
    for f in viz_list:
        if isinstance(f, (int, float)) and 0 < f < 1:
            idxs.append(int(f * (n_slices - 1)))
        else:
            idxs.append(min(int(f), n_slices - 1))

    fig, axs = plt.subplots(len(idxs), 1 + len(part_order) * 2, figsize=(3 * (1 + len(part_order) * 2), 3 * len(idxs)))
    if len(idxs) == 1:
        axs = axs.reshape(1, -1)

    for row, si in enumerate(idxs):
        axs[row, 0].imshow(combined_labels[qid][:, :, si], cmap="tab10", vmin=0, vmax=4)
        axs[row, 0].set_title(f"z={meta_per_case[qid]['common_z'][si]}\\ncombined")
        axs[row, 0].axis("off")
        col = 1
        for p in part_order:
            before = fused_before[p][qid]["pred_128"][:, :, si]
            after = exclusive_prob[p][qid]["pred_128"][:, :, si]
            axs[row, col].imshow(before, cmap="hot", vmin=0, vmax=1)
            axs[row, col].set_title(f"P{p} before")
            axs[row, col].axis("off")
            axs[row, col + 1].imshow(after, cmap="hot", vmin=0, vmax=1)
            axs[row, col + 1].set_title(f"P{p} exclusive")
            axs[row, col + 1].axis("off")
            col += 2

    plt.suptitle(f"{qid} — fused vs exclusive (max prob)")
    plt.tight_layout()
    plt.show()"""
    ),
    code(
        """# 5. Save exclusive predictions
import numpy as np
from pathlib import Path
from datetime import datetime

base_out = Path(config.get("output_dir", "./output_parts_exclusive_max_fusion"))
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
out_dir = base_out / "history" / timestamp
out_dir.mkdir(parents=True, exist_ok=True)
print(f"Saving to {out_dir}")

if config.get("save_predictions", True):
    for qid in query_case_ids:
        for p in part_order:
            np.savez_compressed(
                out_dir / f"{qid}_part{p}_exclusive_max.npz",
                pred_128=exclusive_prob[p][qid]["pred_128"],
                pred_binary=exclusive_bin[p][qid]["pred_128"],
                z_indices=np.array(meta_per_case[qid]["common_z"]),
                part=int(p),
                source_predictions_dir=str(predictions_dir),
            )
        np.savez_compressed(
            out_dir / f"{qid}_combined_labels_exclusive.npz",
            label_128=combined_labels[qid],
            z_indices=np.array(meta_per_case[qid]["common_z"]),
        )
    print("  Per-part exclusive + combined label volumes saved")

if config.get("save_comparison_image", False):
    import matplotlib.pyplot as plt

    viz = config.get("viz_slice_indices", [0.5])
    f = viz[0] if isinstance(viz, list) else viz
    for qid in query_case_ids:
        n_slices = combined_labels[qid].shape[2]
        si = int(f * (n_slices - 1)) if 0 < f < 1 else min(int(f), n_slices - 1)
        fig, axs = plt.subplots(1, 4, figsize=(12, 3))
        axs[0].imshow(combined_labels[qid][:, :, si], cmap="tab10", vmin=0, vmax=4)
        axs[0].set_title("combined exclusive")
        for i, p in enumerate(part_order):
            axs[i + 1].imshow(exclusive_bin[p][qid]["pred_128"][:, :, si], cmap="gray")
            axs[i + 1].set_title(f"part {p}")
        for ax in axs:
            ax.axis("off")
        plt.suptitle(qid)
        plt.tight_layout()
        safe = qid.replace("/", "_").replace("\\\\", "_")
        fig.savefig(out_dir / f"exclusive_{safe}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    print("  Comparison PNGs saved")

summary_path = out_dir / "dice_summary.txt"
with open(summary_path, "w", encoding="utf-8") as f:
    f.write(f"source: {predictions_dir}\\n")
    f.write(f"part_order: {part_order}\\n")
    f.write(f"min_winner_prob: {min_winner_prob}\\n\\n")
    for p in part_order:
        vb = [x for x in dice_before[p].values() if x is not None]
        va = [x for x in dice_after_bin[p].values() if x is not None]
        f.write(f"Part {p} mean Dice before: {np.mean(vb):.4f}\\n")
        f.write(f"Part {p} mean Dice exclusive: {np.mean(va):.4f}\\n\\n")
    for qid in query_case_ids:
        f.write(f"{qid} overlap_before={meta_per_case[qid]['n_overlap_pixels_before']}\\n")
        for p in part_order:
            f.write(
                f"  part {p}: before={dice_before[p][qid]:.4f} "
                f"exclusive={dice_after_bin[p][qid]:.4f}\\n"
            )
print(f"Summary: {summary_path}")"""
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
