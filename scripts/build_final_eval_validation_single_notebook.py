"""Generate notebooks/05-evaluation/universeg-final-evaluation-validation-single-case.ipynb"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "05-evaluation" / "universeg-final-evaluation-validation-single-case.ipynb"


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
    md("""# Final evaluation — single BraTS validation case

Same pipeline as `universeg-final-evaluation-validation.ipynb`, but runs **one** query patient only (default: `BraTS2021_00063`).

1. **Support pool** — 24 training patients from `support_slices_base`
2. **Slicing** — multimodal npz for the single validation case
3. **Whole tumour** — MedSigLIP + pool-cluster on FLAIR
4. **Parts 1/2/4** — ResNet embed-diverse per modality + fixed fusion weights
5. **Dice** + save + visualization for that case

Change `case_id` in `configs/config-final-evaluation-validation-single.yaml` to evaluate another patient."""),

    code("""# 1. Configuration — single validation case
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
CFG_PATH = ROOT / "configs" / "config-final-evaluation-validation-single.yaml"
with open(CFG_PATH) as f:
    config = yaml.safe_load(f)
resolve_config_paths(config, ROOT)

test_data_dir = Path(config["test_data_dir"])
support_data_dir = Path(config["support_data_dir"])
support_slices_base = Path(config["support_slices_base"])
validation_slices_base = Path(config["validation_slices_base"])
output_dir = Path(config["output_dir"])

case_id = str(config["case_id"])
query_ids = [case_id]
support_ids = [str(x) for x in config["support_case_ids"]]

modalities = list(config.get("modalities", MODALITIES_DEFAULT))
tumor_parts = [str(p) for p in config["tumor_parts"]]
part_weights = {
    str(p): {str(m): float(w) for m, w in v.items()}
    for p, v in config["part_fusion_weights"].items()
}
dice_threshold = float(config.get("dice_threshold", 0.5))
wt_modality = str(config.get("wt_modality", "flair"))

run_stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
run_out = output_dir / case_id / run_stamp
run_out.mkdir(parents=True, exist_ok=True)

part_names = {"1": "necrosis", "2": "edema", "4": "enhancing"}

print("Final evaluation — single BraTS validation case")
print(f"  ROOT: {ROOT}")
print(f"  case_id: {case_id}")
print(f"  test_data_dir: {test_data_dir}  (exists={test_data_dir.is_dir()})")
print(f"  support_slices_base: {support_slices_base}")
print(f"  validation_slices_base: {validation_slices_base}")
print(f"  output: {run_out}")
print(f"  support cases: {len(support_ids)}")
print(f"  part fusion weights: {part_weights}")"""),

    code("""# 2. Multimodal slicing — support (optional) + single validation case
from universeg.final_eval_gli import assert_slices_ready, validate_slice_npzs

min_ratio = float(config.get("slice_min_nonzero_ratio", 0.10))
skip_support = bool(config.get("skip_existing_support_slices", True))
skip_query = bool(config.get("skip_existing_slices", True))

missing_support = validate_slice_npzs(support_ids, support_slices_base, modalities)
if any(missing_support[m] for m in modalities):
    print("Some support slice NPZs are missing — slicing from support_data_dir...")
    support_dirs = discover_case_dirs(support_data_dir, support_ids)
    support_stats = run_multimodal_slicing(
        support_dirs,
        support_slices_base,
        modalities,
        min_nonzero_ratio=min_ratio,
        skip_existing=skip_support,
        verbose=True,
    )
    for m, n in support_stats.items():
        print(f"  support {m}: {n}/{len(support_ids)} npz files")
else:
    print("Support slice NPZs already present; skipping support NIfTI slicing.")

assert_slices_ready(support_ids, support_slices_base, modalities)

missing_query = validate_slice_npzs(query_ids, validation_slices_base, modalities)
if any(missing_query[m] for m in modalities):
    if not test_data_dir.is_dir():
        raise FileNotFoundError(f"test_data_dir not found: {test_data_dir}")
    print(f"\\nSlicing {case_id} into validation_slices_base...")
    query_dirs = discover_case_dirs(test_data_dir, query_ids)
    query_stats = run_multimodal_slicing(
        query_dirs,
        validation_slices_base,
        modalities,
        min_nonzero_ratio=min_ratio,
        skip_existing=skip_query,
        verbose=True,
    )
    for m, n in query_stats.items():
        print(f"  validation {m}: {n}/{len(query_ids)} npz files")
else:
    print(f"Validation slice NPZs for {case_id} already present; skipping NIfTI slicing.")

assert_slices_ready(query_ids, validation_slices_base, modalities)
print("All required slice NPZs present.")"""),

    code("""# 3. Whole tumour — MedSigLIP pool-cluster (FLAIR)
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
wt_query_dir = validation_slices_base / f"slices_{wt_modality}"

med_model, med_proc, med_dtype = build_medsiglip(config, embed_device)

def med_embed(lst):
    return embed_medsiglip_slices(
        lst, med_model, med_proc, embed_device, med_dtype,
        int(config.get("medsiglip_embed_batch_size", 8)),
        int(config.get("medsiglip_image_size", 448)),
    )

print("Building WT support pool + MedSigLIP pool-cluster selector...")
pool_slices, pool_masks, wt_select = setup_wt_pool_selector(
    support_ids, wt_support_dir, config, med_embed,
    cache_path=run_out / "wt_pool_cache.npz",
)
print(f"WT support pool: {len(pool_slices)} slices")

print(f"\\nWhole tumour inference: {case_id}...")
wt_result = run_volume_segmentation(
    model, device, case_id, wt_query_dir, pool_slices, pool_masks, wt_select, med_embed
)
wt_result["case_id"] = case_id
wt_results = {case_id: wt_result}

wt_dice = compute_dice({case_id: wt_result}, threshold=dice_threshold)[case_id]
print(f"WT Dice ({case_id}): {wt_dice:.4f}" if wt_dice is not None else f"WT Dice ({case_id}): N/A")"""),

    code("""# 4. Per-part — ResNet embed-diverse per modality, then weighted fusion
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

for part in tumor_parts:
    pname = part_names[part]
    print(f"\\n=== Part {part} ({pname}) ===")
    for mod in modalities:
        w = part_weights[part].get(mod, 0)
        if w <= 0:
            print(f"  skip {mod} (weight 0)")
            continue
        support_sdir = support_slices_base / f"slices_{mod}"
        query_sdir = validation_slices_base / f"slices_{mod}"
        pool_sl, pool_mk = get_all_support_slices_for_part(support_ids, support_sdir, part)
        print(f"  {mod}: pool {len(pool_sl)} slices")
        pool_emb_p = res_embed(pool_sl)
        sel_fn = make_embed_diverse_selector(
            pool_emb_p, pool_mk, config,
            enforce_part_ratio=bool(config.get("enforce_part_ratio_on_final_support", True)),
        )
        r = run_part_volume_segmentation(
            model, device, case_id, query_sdir, part,
            pool_sl, pool_mk, sel_fn, res_embed,
        )
        r["case_id"] = case_id
        part_modality_preds[part][mod][case_id] = r

fused_part_results = {}
part_dice = {}
print("\\nFusing modalities per part...")
for part in tumor_parts:
    weights = part_weights[part]
    active_mods = [m for m in modalities if weights.get(m, 0) > 0]
    common_z, aligned, masks_al = align_modality_preds(
        part_modality_preds[part], active_mods, case_id
    )
    fused = fuse_modalities(aligned, weights)
    fused_part_results[part] = {
        case_id: {
            "pred_128": fused,
            "masks": masks_al,
            "z_indices": common_z,
            "has_gt": np.stack(masks_al).sum() > 0 if masks_al else False,
            "case_id": case_id,
        }
    }
    part_dice[part] = compute_dice(
        {case_id: fused_part_results[part][case_id]}, threshold=dice_threshold
    )[case_id]
    d = part_dice[part]
    print(f"Part {part} ({part_names[part]}) Dice: {d:.4f}" if d is not None else f"Part {part} Dice: N/A")"""),

    code("""# 5. Dice summary + save JSON
print("=" * 72)
print(f"DICE SUMMARY — {case_id}")
print("=" * 72)
print(f"  Whole tumour: {wt_dice:.4f}" if wt_dice is not None else "  Whole tumour: N/A")
for part in tumor_parts:
    d = part_dice.get(part)
    print(f"  Part {part} ({part_names[part]}): {d:.4f}" if d is not None else f"  Part {part}: N/A")

summary = {
    "cohort": "brats_validation_single",
    "case_id": case_id,
    "test_data_dir": str(test_data_dir),
    "n_support": len(support_ids),
    "wt_dice": float(wt_dice) if wt_dice is not None else None,
    "part_dice": {p: (float(part_dice[p]) if part_dice.get(p) is not None else None) for p in tumor_parts},
    "part_weights": part_weights,
    "dice_threshold": dice_threshold,
}
with open(run_out / "dice_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(f"\\nSaved {run_out / 'dice_summary.json'}")"""),

    code("""# 6. Save predictions
if config.get("save_predictions", True):
    np.savez_compressed(run_out / f"{case_id}_wt_fused.npz", pred_128=wt_results[case_id]["pred_128"])
    for part in tumor_parts:
        np.savez_compressed(
            run_out / f"{case_id}_part{part}_fused.npz",
            pred_128=fused_part_results[part][case_id]["pred_128"],
        )
    with open(run_out / "support_query_ids.txt", "w") as f:
        f.write("support:\\n")
        f.write("\\n".join(support_ids))
        f.write("\\n\\nvalidation_query:\\n")
        f.write(case_id)
    print(f"Predictions saved under {run_out}")"""),

    code("""# 7. Visualize — WT + parts at several slice positions
import matplotlib.pyplot as plt
from universeg.predict_utils import load_case

viz_dir = run_out / "viz"
viz_dir.mkdir(exist_ok=True)
slice_fracs = [float(x) for x in config.get("viz_slice_indices", [0.25, 0.5, 0.75])]


def save_viz(qid, part, result, tag, mod_img, slice_idx):
    pred = result["pred_128"]
    masks = result["masks"]
    si = min(slice_idx, pred.shape[2] - 1)
    fig, axs = plt.subplots(1, 4, figsize=(12, 3))
    axs[0].imshow(mod_img[si], cmap="gray")
    axs[0].set_title("MRI")
    axs[1].imshow(masks[si], cmap="gray")
    axs[1].set_title("GT")
    axs[2].imshow(pred[:, :, si], cmap="hot", vmin=0, vmax=1)
    axs[2].set_title("Pred")
    axs[3].imshow(pred[:, :, si] > dice_threshold, cmap="gray")
    axs[3].set_title("Bin")
    for ax in axs:
        ax.axis("off")
    d = compute_dice({qid: result}, threshold=dice_threshold)[qid]
    plt.suptitle(f"{tag} | {qid} part={part} z={si} Dice={d:.3f}" if d is not None else f"{tag} | {qid} z={si}")
    safe = qid.replace("/", "_")
    fig.savefig(viz_dir / f"{tag}_{part}_{safe}_z{si}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


n_slices = wt_results[case_id]["pred_128"].shape[2]
for frac in slice_fracs:
    si = min(int(frac * n_slices), n_slices - 1)
    save_viz(case_id, "wt", wt_results[case_id], "wt", wt_results[case_id]["images"], si)

for part in tumor_parts:
    mod = max(part_weights[part], key=part_weights[part].get)
    qd = load_case(case_id, validation_slices_base / f"slices_{mod}")
    imgs = [qd["images"][i] for i in range(len(qd["images"]))]
    n_slices = fused_part_results[part][case_id]["pred_128"].shape[2]
    for frac in slice_fracs:
        si = min(int(frac * n_slices), n_slices - 1)
        save_viz(case_id, part, fused_part_results[part][case_id], "part", imgs, si)

print(f"Visualizations saved to {viz_dir}")"""),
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
