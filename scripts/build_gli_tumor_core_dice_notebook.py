"""Generate notebooks/05-evaluation/universeg-gli-tumor-core-dice.ipynb"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "05-evaluation" / "universeg-gli-tumor-core-dice.ipynb"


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
    md("""# GLI evaluation — Tumor Core (TC) Dice

Computes **Tumor Core** Dice on query patients from `scripts/run_final_eval_gli.py` outputs.

**TC** = union of **necrosis** (part `1`, NETC) and **enhancing tumour** (part `4`, ET), matching the BraTS/Synapse region definition used alongside WT and ET.

For each query case:
1. Load fused checkpoints `fused/p1/{case}.npz` and `fused/p4/{case}.npz`
2. Align slices on common `z_indices`
3. Binarise each part at `dice_threshold`, take the **union** for pred and GT
4. Compute volumetric Dice over the aligned 128×128 slice stack

Edit `configs/config-gli-tumor-core-dice.yaml` (`checkpoint_dir`) then run all cells."""),

    code("""# 1. Configuration
import json
import yaml
from pathlib import Path

for _d in (Path.cwd().resolve(), Path.cwd().resolve().parent):
    _p = _d / "ensure_repo_path.py"
    if _p.is_file():
        exec(compile(_p.read_text(encoding="utf-8"), str(_p), "exec"))
        break

from universeg.predict_utils import repo_root, resolve_config_paths
from universeg.final_eval_gli import read_json, checkpoint_case_path, load_pred_checkpoint

ROOT = repo_root()
CFG_PATH = ROOT / "configs" / "config-gli-tumor-core-dice.yaml"
with open(CFG_PATH) as f:
    config = yaml.safe_load(f)
resolve_config_paths(config, ROOT)

ckpt_dir = (config.get("checkpoint_dir") or "").strip()
summary_path = (config.get("dice_summary_path") or "").strip()

if not ckpt_dir and summary_path:
    sp = Path(summary_path)
    if sp.is_file():
        ckpt_dir = read_json(sp).get("checkpoint_dir", "")
if not ckpt_dir and summary_path:
    sp = Path(summary_path)
    if sp.is_file():
        ckpt_dir = str(sp.parent)

ckpt_dir = Path(ckpt_dir) if ckpt_dir else None
if ckpt_dir is None or not ckpt_dir.is_dir():
    raise FileNotFoundError(
        "Set checkpoint_dir in configs/config-gli-tumor-core-dice.yaml to the "
        "run_final_eval_gli.py checkpoint folder (contains fused/, meta.json)."
    )

meta_path = ckpt_dir / "meta.json"
if not meta_path.is_file():
    raise FileNotFoundError(f"meta.json not found in {ckpt_dir}")
meta = read_json(meta_path)
query_ids = list(meta["query_ids"])
dice_threshold = float(config.get("dice_threshold", meta.get("dice_threshold", 0.5)))
part_nec = str(config.get("necrosis_part", "1"))
part_et = str(config.get("et_part", "4"))

out_json = (config.get("output_json") or "").strip()
out_json = Path(out_json) if out_json else ckpt_dir / "dice_tumor_core.json"

print("GLI Tumor Core (TC) Dice")
print(f"  checkpoint_dir: {ckpt_dir}")
print(f"  query patients: {len(query_ids)}")
print(f"  dice_threshold: {dice_threshold}")
print(f"  TC = part {part_nec} (necrosis) ∪ part {part_et} (ET)")
print(f"  output_json: {out_json}")"""),

    code("""# 2. TC Dice helpers
import numpy as np


def align_parts_on_z(r_a, r_b):
    za = {int(z): j for j, z in enumerate(r_a["z_indices"])}
    zb = {int(z): j for j, z in enumerate(r_b["z_indices"])}
    common = sorted(set(za) & set(zb))
    if not common:
        return None
    pa = np.stack([r_a["pred_128"][:, :, za[z]] for z in common], axis=-1)
    pb = np.stack([r_b["pred_128"][:, :, zb[z]] for z in common], axis=-1)
    ma = np.stack([np.asarray(r_a["masks"][za[z]], dtype=np.float32) for z in common], axis=-1)
    mb = np.stack([np.asarray(r_b["masks"][zb[z]], dtype=np.float32) for z in common], axis=-1)
    return pa, pb, ma, mb, common


def dice_binary_union(pred_a, pred_b, gt_a, gt_b, threshold):
    pred_tc = ((pred_a > threshold) | (pred_b > threshold)).astype(np.float32)
    gt_tc = ((gt_a > 0) | (gt_b > 0)).astype(np.float32)
    if gt_tc.sum() <= 0:
        return None
    inter = (pred_tc * gt_tc).sum()
    return float(2 * inter / (pred_tc.sum() + gt_tc.sum() + 1e-8))


def tc_dice_for_case(ckpt_dir, case_id, part_nec, part_et, threshold):
    p_nec = checkpoint_case_path(ckpt_dir, "fused", case_id, part=part_nec)
    p_et = checkpoint_case_path(ckpt_dir, "fused", case_id, part=part_et)
    if not p_nec.is_file() or not p_et.is_file():
        return None, "missing fused checkpoint"
    r_nec = load_pred_checkpoint(p_nec, case_id)
    r_et = load_pred_checkpoint(p_et, case_id)
    if not r_nec.get("has_gt", True) or not r_et.get("has_gt", True):
        return None, "no ground truth"
    aligned = align_parts_on_z(r_nec, r_et)
    if aligned is None:
        return None, "no common z slices"
    pa, pb, ma, mb, _z = aligned
    return dice_binary_union(pa, pb, ma, mb, threshold), None


print("Helpers ready.")"""),

    code("""# 3. Per-case TC Dice + summary
tc_dice = {}
skipped = {}

for qid in query_ids:
    score, reason = tc_dice_for_case(ckpt_dir, qid, part_nec, part_et, dice_threshold)
    if score is None:
        skipped[qid] = reason or "unknown"
    else:
        tc_dice[qid] = score

vals = list(tc_dice.values())
mean_tc = float(np.mean(vals)) if vals else None
std_tc = float(np.std(vals)) if vals else None

print("=" * 72)
print("TUMOR CORE (TC) DICE — necrosis ∪ ET")
print("=" * 72)
print(f"  {'case_id':<32} {'TC Dice':>10}")
for qid in sorted(tc_dice.keys(), key=lambda q: tc_dice[q], reverse=True)[:20]:
    print(f"  {qid:<32} {tc_dice[qid]:10.4f}")
if len(tc_dice) > 20:
    print(f"  ... ({len(tc_dice) - 20} more cases)")
if mean_tc is not None:
    print(f"\\n  MEAN TC Dice: {mean_tc:.4f}  (std {std_tc:.4f}, n={len(vals)})")
else:
    print("\\n  No valid TC Dice scores computed.")

if skipped:
    print(f"\\n  Skipped {len(skipped)} cases (first 5):")
    for qid, reason in list(skipped.items())[:5]:
        print(f"    {qid}: {reason}")

# Compare with individual part Dice if available
part_dice_paths = {
    part_nec: ckpt_dir / "dice_fused" / f"p{part_nec}.json",
    part_et: ckpt_dir / "dice_fused" / f"p{part_et}.json",
}
print("\\nReference — mean fused part Dice from run_final_eval_gli.py:")
for part, path in part_dice_paths.items():
    if path.is_file():
        pd = read_json(path)
        pv = [v for v in pd.values() if v is not None]
        label = "necrosis" if part == part_nec else "ET"
        if pv:
            print(f"  Part {part} ({label}): {np.mean(pv):.4f}  (n={len(pv)})")

summary = {
    "metric": "tumor_core_dice",
    "definition": f"union(part_{part_nec}_necrosis, part_{part_et}_et)",
    "checkpoint_dir": str(ckpt_dir),
    "dice_threshold": dice_threshold,
    "n_query": len(query_ids),
    "n_scored": len(tc_dice),
    "n_skipped": len(skipped),
    "mean_tc_dice": mean_tc,
    "std_tc_dice": std_tc,
    "per_case": tc_dice,
    "skipped": skipped,
}
with open(out_json, "w") as f:
    json.dump(summary, f, indent=2)
print(f"\\nSaved {out_json}")"""),

    code("""# 4. Optional — histogram of TC Dice across query cohort
import matplotlib.pyplot as plt

if not tc_dice:
    print("No scores to plot.")
else:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(list(tc_dice.values()), bins=30, color="#2563eb", edgecolor="white")
    ax.axvline(mean_tc, color="#dc2626", linestyle="--", label=f"mean={mean_tc:.3f}")
    ax.set_xlabel("TC Dice")
    ax.set_ylabel("Number of cases")
    ax.set_title("Tumor Core Dice — GLI query cohort")
    ax.legend()
    fig.tight_layout()
    hist_path = out_json.parent / "dice_tumor_core_hist.png"
    fig.savefig(hist_path, dpi=120)
    plt.show()
    print(f"Saved {hist_path}")"""),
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
