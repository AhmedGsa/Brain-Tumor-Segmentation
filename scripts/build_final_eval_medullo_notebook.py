"""Generate notebooks/universeg-final-evaluation-medullo.ipynb"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "universeg-final-evaluation-medullo.ipynb"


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
    md("""# Final evaluation — Medulloblastoma cohort

Same frozen pipeline as `universeg-final-evaluation-validation-single-case.ipynb`, applied to **all Medullo_*** cases:

1. **Support pool** — 24 BraTS glioma patients (`support_slices_base`)
2. **Slicing** — multimodal npz for each medullo case under `medullo_slices_base`
3. **Whole tumour** — MedSigLIP + pool-cluster on FLAIR
4. **Parts 1/2/4** — ResNet embed-diverse per modality + fixed fusion weights
5. **Save** predictions + **visualize WT, necrosis, edema, and ET** for every case

Medullo cases typically have **no glioma-style segmentation masks**; Dice may be N/A. Visualizations focus on predicted probability maps.

Edit `configs/config-final-evaluation-medullo.yaml` then run all cells."""),

    code("""# 1. Configuration — medullo query cohort
import json
import yaml
from pathlib import Path
from datetime import datetime

for _d in (Path.cwd().resolve(), Path.cwd().resolve().parent):
    _p = _d / "ensure_repo_path.py"
    if _p.is_file():
        exec(compile(_p.read_text(encoding="utf-8"), str(_p), "exec"))
        break

from universeg.predict_utils import repo_root, resolve_config_paths, compute_dice
from universeg.final_eval_gli import (
    discover_case_dirs,
    run_multimodal_slicing,
    MODALITIES_DEFAULT,
)

ROOT = repo_root()
CFG_PATH = ROOT / "configs" / "config-final-evaluation-medullo.yaml"
with open(CFG_PATH) as f:
    config = yaml.safe_load(f)
resolve_config_paths(config, ROOT)

query_data_dir = Path(config["query_data_dir"])
support_data_dir = Path(config["support_data_dir"])
support_slices_base = Path(config["support_slices_base"])
medullo_slices_base = Path(config["medullo_slices_base"])
output_dir = Path(config["output_dir"])

support_ids = [str(x) for x in config["support_case_ids"]]
explicit = config.get("query_case_ids") or []
if explicit:
    query_ids = [str(x) for x in explicit]
else:
    if not query_data_dir.is_dir():
        query_ids = []
        print(f"[warn] query_data_dir does not exist: {query_data_dir}")
    else:
        query_ids = sorted(
            d.name for d in query_data_dir.iterdir()
            if d.is_dir() and d.name.startswith("Medullo_") and any(d.glob("*.nii*"))
        )

modalities = list(config.get("modalities", MODALITIES_DEFAULT))
tumor_parts = [str(p) for p in config["tumor_parts"]]
part_weights = {
    str(p): {str(m): float(w) for m, w in v.items()}
    for p, v in config["part_fusion_weights"].items()
}
dice_threshold = float(config.get("dice_threshold", 0.5))
wt_modality = str(config.get("wt_modality", "flair"))

run_stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
run_out = output_dir / "history" / run_stamp
run_out.mkdir(parents=True, exist_ok=True)

part_names = {"1": "necrosis", "2": "edema", "4": "enhancing"}
part_labels = {"wt": "Whole tumour", "1": "Necrosis (NETC)", "2": "Edema (SNFH)", "4": "ET"}

print("Final evaluation — Medulloblastoma cohort")
print(f"  ROOT: {ROOT}")
print(f"  query_data_dir: {query_data_dir}  (exists={query_data_dir.is_dir()})")
print(f"  support_slices_base: {support_slices_base}")
print(f"  medullo_slices_base: {medullo_slices_base}")
print(f"  output: {run_out}")
print(f"  support cases: {len(support_ids)}")
print(f"  medullo queries: {len(query_ids)} -> {query_ids}")
print(f"  part fusion weights: {part_weights}")"""),

    code("""# 2. Multimodal slicing — support (optional) + all medullo cases
from universeg.final_eval_gli import assert_slices_ready, validate_slice_npzs

if not query_ids:
    raise RuntimeError("No Medullo cases found. Set query_case_ids or place Medullo_* folders under query_data_dir.")

min_ratio = float(config.get("slice_min_nonzero_ratio", 0.10))
skip_support = bool(config.get("skip_existing_support_slices", True))
skip_query = bool(config.get("skip_existing_slices", True))

missing_support = validate_slice_npzs(support_ids, support_slices_base, modalities)
if any(missing_support[m] for m in modalities):
    print("Slicing support pool from support_data_dir...")
    support_dirs = discover_case_dirs(support_data_dir, support_ids)
    support_stats = run_multimodal_slicing(
        support_dirs, support_slices_base, modalities,
        min_nonzero_ratio=min_ratio, skip_existing=skip_support, verbose=True,
    )
    for m, n in support_stats.items():
        print(f"  support {m}: {n}/{len(support_ids)} npz")
else:
    print("Support slice NPZs present; skipping support slicing.")
assert_slices_ready(support_ids, support_slices_base, modalities)

missing_query = validate_slice_npzs(query_ids, medullo_slices_base, modalities)
if any(missing_query[m] for m in modalities):
    if not query_data_dir.is_dir():
        raise FileNotFoundError(f"query_data_dir not found: {query_data_dir}")
    print(f"\\nSlicing {len(query_ids)} medullo cases...")
    query_dirs = discover_case_dirs(query_data_dir, query_ids)
    query_stats = run_multimodal_slicing(
        query_dirs, medullo_slices_base, modalities,
        min_nonzero_ratio=min_ratio, skip_existing=skip_query, verbose=True,
    )
    for m, n in query_stats.items():
        print(f"  medullo {m}: {n}/{len(query_ids)} npz")
else:
    print("Medullo slice NPZs present; skipping NIfTI slicing.")
assert_slices_ready(query_ids, medullo_slices_base, modalities)
print("All required slice NPZs present.")"""),

    code("""# 3. Whole tumour — MedSigLIP pool-cluster (all medullo cases)
import numpy as np
import torch

from universeg.final_eval_gli import (
    build_medsiglip,
    embed_medsiglip_slices,
    setup_wt_pool_selector,
    run_volume_segmentation,
)
from universeg.predict_utils import load_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, _ = load_model(config["checkpoint"])
embed_device = device

wt_support_dir = support_slices_base / f"slices_{wt_modality}"
wt_query_dir = medullo_slices_base / f"slices_{wt_modality}"

med_model, med_proc, med_dtype = build_medsiglip(config, embed_device)

def med_embed(lst):
    return embed_medsiglip_slices(
        lst, med_model, med_proc, embed_device, med_dtype,
        int(config.get("medsiglip_embed_batch_size", 8)),
        int(config.get("medsiglip_image_size", 448)),
    )

print("Building WT support pool + selector...")
pool_slices, pool_masks, wt_select = setup_wt_pool_selector(
    support_ids, wt_support_dir, config, med_embed,
    cache_path=run_out / "wt_pool_cache.npz",
)
print(f"WT support pool: {len(pool_slices)} slices")

wt_results = {}
wt_dice = {}
print(f"\\nWhole tumour inference ({len(query_ids)} cases)...")
for qi, qid in enumerate(query_ids):
    print(f"  [{qi+1}/{len(query_ids)}] {qid}...", flush=True)
    r = run_volume_segmentation(
        model, device, qid, wt_query_dir, pool_slices, pool_masks, wt_select, med_embed
    )
    r["case_id"] = qid
    wt_results[qid] = r
    wt_dice[qid] = compute_dice({qid: r}, threshold=dice_threshold)[qid]

wt_vals = [v for v in wt_dice.values() if v is not None]
if wt_vals:
    print(f"WT mean Dice: {np.mean(wt_vals):.4f} (n={len(wt_vals)})")
else:
    print("WT Dice: N/A (no ground-truth masks on medullo cases)")"""),

    code("""# 4. Per-part — ResNet embed-diverse + fusion (all medullo cases)
from universeg.final_eval_gli import (
    build_resnet18,
    embed_resnet_slices,
    get_all_support_slices_for_part,
    make_embed_diverse_selector,
    run_part_volume_segmentation,
    fuse_modalities,
    align_modality_preds,
)

resnet = build_resnet18(embed_device)
img_size = int(config.get("embed_image_size", 224))
ebatch = int(config.get("embed_batch_size", 32))

def res_embed(lst):
    return embed_resnet_slices(lst, resnet, embed_device, ebatch, img_size)

part_modality_preds = {p: {m: {} for m in modalities} for p in tumor_parts}
part_selectors = {}

for part in tumor_parts:
    pname = part_names[part]
    print(f"\\n=== Part {part} ({pname}) ===")
    part_selectors[part] = {}
    for mod in modalities:
        w = part_weights[part].get(mod, 0)
        if w <= 0:
            continue
        support_sdir = support_slices_base / f"slices_{mod}"
        pool_sl, pool_mk = get_all_support_slices_for_part(support_ids, support_sdir, part)
        print(f"  {mod}: pool {len(pool_sl)} slices")
        pool_emb_p = res_embed(pool_sl)
        part_selectors[part][mod] = (
            pool_sl, pool_mk,
            make_embed_diverse_selector(
                pool_emb_p, pool_mk, config,
                enforce_part_ratio=bool(config.get("enforce_part_ratio_on_final_support", True)),
            ),
        )

    for qi, qid in enumerate(query_ids):
        print(f"    infer {qid} ({qi+1}/{len(query_ids)})", flush=True)
        for mod in part_selectors[part]:
            pool_sl, pool_mk, sel_fn = part_selectors[part][mod]
            query_sdir = medullo_slices_base / f"slices_{mod}"
            r = run_part_volume_segmentation(
                model, device, qid, query_sdir, part,
                pool_sl, pool_mk, sel_fn, res_embed,
            )
            r["case_id"] = qid
            part_modality_preds[part][mod][qid] = r

fused_part_results = {p: {} for p in tumor_parts}
part_dice = {p: {} for p in tumor_parts}
print("\\nFusing modalities per part...")
for part in tumor_parts:
    weights = part_weights[part]
    active_mods = [m for m in modalities if weights.get(m, 0) > 0]
    for qid in query_ids:
        common_z, aligned, masks_al = align_modality_preds(
            part_modality_preds[part], active_mods, qid
        )
        fused = fuse_modalities(aligned, weights)
        fused_part_results[part][qid] = {
            "pred_128": fused,
            "masks": masks_al,
            "z_indices": common_z,
            "has_gt": np.stack(masks_al).sum() > 0 if masks_al else False,
            "case_id": qid,
        }
        part_dice[part][qid] = compute_dice(
            {qid: fused_part_results[part][qid]}, threshold=dice_threshold
        )[qid]

for part in tumor_parts:
    vals = [v for v in part_dice[part].values() if v is not None]
    label = part_names[part]
    if vals:
        print(f"Part {part} ({label}) mean Dice: {np.mean(vals):.4f}")
    else:
        print(f"Part {part} ({label}) Dice: N/A")"""),

    code("""# 5. Summary + save predictions
print("=" * 72)
print("MEDULLO COHORT SUMMARY")
print("=" * 72)
for qid in query_ids:
    wd = wt_dice.get(qid)
    parts_str = ", ".join(
        f"{part_names[p]}={part_dice[p].get(qid):.3f}" if part_dice[p].get(qid) is not None
        else f"{part_names[p]}=N/A"
        for p in tumor_parts
    )
    wt_str = f"{wd:.4f}" if wd is not None else "N/A"
    print(f"  {qid:<16} WT={wt_str}  {parts_str}")

summary = {
    "cohort": "medulloblastoma",
    "query_ids": query_ids,
    "n_support": len(support_ids),
    "wt_dice": {q: (float(v) if v is not None else None) for q, v in wt_dice.items()},
    "part_dice": {
        p: {q: (float(part_dice[p][q]) if part_dice[p].get(q) is not None else None) for q in query_ids}
        for p in tumor_parts
    },
    "part_weights": part_weights,
    "dice_threshold": dice_threshold,
}
with open(run_out / "dice_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(f"\\nSaved {run_out / 'dice_summary.json'}")

if config.get("save_predictions", True):
    for qid in query_ids:
        np.savez_compressed(run_out / f"{qid}_wt_fused.npz", pred_128=wt_results[qid]["pred_128"])
        for part in tumor_parts:
            np.savez_compressed(
                run_out / f"{qid}_part{part}_fused.npz",
                pred_128=fused_part_results[part][qid]["pred_128"],
            )
    with open(run_out / "support_query_ids.txt", "w") as f:
        f.write("support:\\n")
        f.write("\\n".join(support_ids))
        f.write("\\n\\nmedullo_query:\\n")
        f.write("\\n".join(query_ids))
    print(f"Predictions saved under {run_out}")"""),

    code("""# 6. Visualizations — all parts (WT + necrosis + edema + ET) per case
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from universeg.predict_utils import load_case

viz_dir = run_out / "viz"
viz_dir.mkdir(exist_ok=True)
slice_fracs = [float(x) for x in config.get("viz_slice_indices", [0.25, 0.5, 0.75])]

PART_COLORS = {
    "wt": "#059669",
    "1": "#b45309",
    "2": "#2563eb",
    "4": "#dc2626",
}


def slice_index_for_frac(n_slices, frac):
    return min(max(0, int(frac * n_slices)), n_slices - 1)


def get_flair_images(qid):
    qd = load_case(qid, medullo_slices_base / f"slices_{wt_modality}")
    return [qd["images"][i] for i in range(len(qd["images"]))], qd


def save_all_parts_panel(qid, si, tag="all_parts"):
    \"\"\"Two rows: FLAIR | WT | Necrosis | Edema | ET — probability (top) and binary (bottom).\"\"\"
    flair_imgs, _ = get_flair_images(qid)
    wt_pred = wt_results[qid]["pred_128"]
    si_wt = min(si, wt_pred.shape[2] - 1)

    panels = [
        (wt_pred, si_wt, "Whole tumour"),
        (fused_part_results["1"][qid]["pred_128"], si, "Necrosis"),
        (fused_part_results["2"][qid]["pred_128"], si, "Edema"),
        (fused_part_results["4"][qid]["pred_128"], si, "ET"),
    ]

    fig, axs = plt.subplots(2, 5, figsize=(14, 5.5))
    axs[0, 0].imshow(flair_imgs[si_wt], cmap="gray")
    axs[0, 0].set_title("FLAIR")
    axs[1, 0].axis("off")

    for col, (pred, si_ref, title) in enumerate(panels, start=1):
        si_p = min(si_ref, pred.shape[2] - 1)
        prob = pred[:, :, si_p]
        axs[0, col].imshow(prob, cmap="hot", vmin=0, vmax=1)
        axs[0, col].set_title(title)
        axs[1, col].imshow(prob > dice_threshold, cmap="gray", vmin=0, vmax=1)
        axs[1, col].set_title(f"{title} bin")

    for ax in axs.flat:
        ax.axis("off")

    plt.suptitle(f"{qid} | slice {si_wt} | threshold={dice_threshold}", fontsize=11)
    fig.tight_layout()
    safe = qid.replace("/", "_")
    fig.savefig(viz_dir / f"{tag}_{safe}_z{si_wt}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def save_overlay_panel(qid, si):
    \"\"\"FLAIR + colour overlay of all binary part masks.\"\"\"
    flair_imgs, _ = get_flair_images(qid)
    si_wt = min(si, wt_results[qid]["pred_128"].shape[2] - 1)
    base = flair_imgs[si_wt]

    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    axs[0].imshow(base, cmap="gray")
    axs[0].set_title("FLAIR")
    axs[0].axis("off")

    overlay = np.stack([base, base, base], axis=-1)
    alpha = 0.45
    for part, color_hex in [("wt", PART_COLORS["wt"]), ("2", PART_COLORS["2"]),
                            ("1", PART_COLORS["1"]), ("4", PART_COLORS["4"])]:
        if part == "wt":
            pred = wt_results[qid]["pred_128"]
        else:
            pred = fused_part_results[part][qid]["pred_128"]
        si_p = min(si_wt, pred.shape[2] - 1)
        m = pred[:, :, si_p] > dice_threshold
        if not m.any():
            continue
        rgb = np.array(plt.matplotlib.colors.to_rgb(color_hex))
        for c in range(3):
            overlay[:, :, c] = np.where(m, (1 - alpha) * overlay[:, :, c] + alpha * rgb[c], overlay[:, :, c])

    axs[1].imshow(overlay)
    axs[1].set_title("Overlay: WT, edema, necrosis, ET")
    axs[1].axis("off")
    axs[1].legend(
        handles=[
            Patch(facecolor=PART_COLORS["wt"], label="WT"),
            Patch(facecolor=PART_COLORS["2"], label="Edema"),
            Patch(facecolor=PART_COLORS["1"], label="Necrosis"),
            Patch(facecolor=PART_COLORS["4"], label="ET"),
        ],
        loc="lower right", fontsize=7, framealpha=0.85,
    )
    plt.suptitle(f"{qid} | combined structures z={si_wt}")
    fig.tight_layout()
    safe = qid.replace("/", "_")
    fig.savefig(viz_dir / f"overlay_{safe}_z{si_wt}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


for qid in query_ids:
    n_wt = wt_results[qid]["pred_128"].shape[2]
    for frac in slice_fracs:
        si = slice_index_for_frac(n_wt, frac)
        if config.get("save_all_parts_panel", True):
            save_all_parts_panel(qid, si)
        save_overlay_panel(qid, si)

    if config.get("save_per_part_viz", True):
        for part in tumor_parts:
            mod = max(part_weights[part], key=part_weights[part].get)
            qd = load_case(qid, medullo_slices_base / f"slices_{mod}")
            imgs = [qd["images"][i] for i in range(len(qd["images"]))]
            pred = fused_part_results[part][qid]["pred_128"]
            for frac in slice_fracs:
                si = slice_index_for_frac(pred.shape[2], frac)
                fig, axs = plt.subplots(1, 3, figsize=(9, 3))
                axs[0].imshow(imgs[min(si, len(imgs)-1)], cmap="gray")
                axs[0].set_title(f"{part_labels[part]} — MRI")
                axs[1].imshow(pred[:, :, si], cmap="hot", vmin=0, vmax=1)
                axs[1].set_title("Probability")
                axs[2].imshow(pred[:, :, si] > dice_threshold, cmap="gray")
                axs[2].set_title("Binary")
                for ax in axs:
                    ax.axis("off")
                plt.suptitle(f"{qid} | {part_labels[part]} z={si}")
                safe = qid.replace("/", "_")
                fig.savefig(viz_dir / f"part{part}_{safe}_z{si}.png", dpi=120, bbox_inches="tight")
                plt.close(fig)

        for frac in slice_fracs:
            si = slice_index_for_frac(n_wt, frac)
            fig, axs = plt.subplots(1, 3, figsize=(9, 3))
            imgs = wt_results[qid]["images"]
            pred = wt_results[qid]["pred_128"]
            axs[0].imshow(imgs[si], cmap="gray")
            axs[0].set_title("WT — FLAIR")
            axs[1].imshow(pred[:, :, si], cmap="hot", vmin=0, vmax=1)
            axs[1].set_title("Probability")
            axs[2].imshow(pred[:, :, si] > dice_threshold, cmap="gray")
            axs[2].set_title("Binary")
            for ax in axs:
                ax.axis("off")
            plt.suptitle(f"{qid} | Whole tumour z={si}")
            safe = qid.replace("/", "_")
            fig.savefig(viz_dir / f"wt_{safe}_z{si}.png", dpi=120, bbox_inches="tight")
            plt.close(fig)

print(f"Visualizations saved to {viz_dir}")
print("  all_parts_*  — FLAIR + WT + necrosis + edema + ET (prob + bin)")
print("  overlay_*    — colour overlay of all structures")
print("  wt_* / part* — per-structure detail panels")"""),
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
