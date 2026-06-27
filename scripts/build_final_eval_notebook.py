"""Generate universeg-final-evaluation-gli-umap.ipynb"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "05-evaluation" / "universeg-final-evaluation-gli-umap.ipynb"


def code(s):
    return {"cell_type": "code", "metadata": {}, "source": [ln + "\n" for ln in s.strip().split("\n")], "outputs": [], "execution_count": None}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": [ln + "\n" for ln in s.strip().split("\n")]}


cells = [
    md("""# Final evaluation — BraTS2023-GLI (UMAP folds)

End-to-end pipeline:

1. **UMAP folds** — 1 fold support, 3 folds query (`configs/brats2023-gli-umap-folds.json`)
2. **Slicing** — multimodal npz under `slices_base`
3. **Whole tumour** — MedSigLIP + pool-cluster on FLAIR (`universeg-predict-cosine-support-medsiglip-pool-cluster.ipynb` logic)
4. **Parts 1/2/4** — ResNet embed-diverse per modality + **fixed fusion weights**
5. **Dice** — per case / per part + summary
6. **Save** + visualize best/worst predictions

Edit `configs/config-final-evaluation-gli.yaml` then run all cells.

**Recommended:** use the resumable script instead (checkpoints after each case):

`python scripts/run_final_eval_gli.py --config configs/config-final-evaluation-gli.yaml`"""),

    code("""# 1. Configuration and fold split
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
    load_umap_folds,
    get_fold_split,
    discover_case_dirs,
    run_multimodal_slicing,
    MODALITIES_DEFAULT,
)

ROOT = repo_root()
CFG_PATH = ROOT / "configs" / "config-final-evaluation-gli.yaml"
with open(CFG_PATH) as f:
    config = yaml.safe_load(f)
resolve_config_paths(config, ROOT)

raw_data_dir = Path(config["raw_data_dir"])
slices_base = Path(config["slices_base"])
output_dir = Path(config["output_dir"])
support_fold = int(config["support_fold"])
query_folds = [int(x) for x in config["query_folds"]]
modalities = list(config.get("modalities", MODALITIES_DEFAULT))
tumor_parts = [str(p) for p in config["tumor_parts"]]
part_weights = {str(p): {str(m): float(w) for m, w in v.items()} for p, v in config["part_fusion_weights"].items()}
dice_threshold = float(config.get("dice_threshold", 0.5))
wt_modality = str(config.get("wt_modality", "flair"))

folds_path = ROOT / config["umap_folds_json"]
if not folds_path.is_file():
    folds_path = Path(config["umap_folds_json"])
folds_data = load_umap_folds(folds_path)
support_ids, query_ids = get_fold_split(folds_data, support_fold, query_folds)

all_ids = sorted(set(support_ids) | set(query_ids))
case_dirs = discover_case_dirs(raw_data_dir, all_ids)

run_stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
run_out = output_dir / "history" / run_stamp
run_out.mkdir(parents=True, exist_ok=True)

part_names = {"1": "necrosis", "2": "edema", "4": "enhancing"}

print("Final evaluation GLI")
print(f"  raw_data_dir: {raw_data_dir}")
print(f"  slices_base: {slices_base}")
print(f"  output: {run_out}")
print(f"  support_fold: {support_fold}  ({len(support_ids)} patients)")
print(f"  query_folds: {query_folds}  ({len(query_ids)} patients)")
print(f"  part fusion weights: {part_weights}")"""),

    code("""# 2. Multimodal slicing (support + query)
from universeg.final_eval_gli import assert_slices_ready

print("Slicing multimodal volumes...")
slice_stats = run_multimodal_slicing(
    case_dirs,
    slices_base,
    modalities,
    min_nonzero_ratio=float(config.get("slice_min_nonzero_ratio", 0.10)),
    skip_existing=bool(config.get("skip_existing_slices", True)),
    verbose=True,
)
for m, n in slice_stats.items():
    print(f"  {m}: {n}/{len(all_ids)} npz files")
assert_slices_ready(all_ids, slices_base, modalities)
print("All slice NPZs present.")"""),

    code("""# 3. Whole tumour — MedSigLIP pool-cluster (FLAIR)
import numpy as np
import torch

from universeg.final_eval_gli import (
    assert_slices_ready,
    build_medsiglip,
    embed_medsiglip_slices,
    get_all_support_slices,
    make_pool_cluster_selector,
    run_volume_segmentation,
)

assert_slices_ready(all_ids, slices_base, [wt_modality])

from universeg.predict_utils import load_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, _ = load_model(config["checkpoint"])
embed_device = device

wt_slices_dir = slices_base / f"slices_{wt_modality}"
pool_slices, pool_masks = get_all_support_slices(support_ids, wt_slices_dir)
print(f"WT support pool: {len(pool_slices)} slices")

med_model, med_proc, med_dtype = build_medsiglip(config, embed_device)

def med_embed(lst):
    return embed_medsiglip_slices(
        lst, med_model, med_proc, embed_device, med_dtype,
        int(config.get("medsiglip_embed_batch_size", 8)),
        int(config.get("medsiglip_image_size", 448)),
    )

print("Precomputing MedSigLIP pool embeddings...")
pool_emb = med_embed(pool_slices)
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
Xs = StandardScaler().fit_transform(pool_emb.astype(np.float64))
n_clust = min(int(config["diversity_candidate_count"]), len(pool_slices))
pool_labels = KMeans(n_clusters=n_clust, n_init=int(config["kmeans_n_init"]), random_state=int(config["kmeans_random_state"])).fit_predict(Xs)
wt_select = make_pool_cluster_selector(pool_emb, pool_masks, pool_labels, n_clust, config)

wt_results = {}
print(f"\\nWhole tumour inference ({len(query_ids)} queries)...")
for qi, qid in enumerate(query_ids):
    if qi % 10 == 0:
        print(f"  [{qi+1}/{len(query_ids)}] {qid}...", flush=True)
    r = run_volume_segmentation(model, device, qid, wt_slices_dir, pool_slices, pool_masks, wt_select, med_embed)
    r["case_id"] = qid
    wt_results[qid] = r

wt_dice = {qid: compute_dice({qid: wt_results[qid]}, threshold=dice_threshold)[qid] for qid in query_ids}
wt_vals = [v for v in wt_dice.values() if v is not None]
print(f"WT mean Dice: {np.mean(wt_vals):.4f}  (n={len(wt_vals)})")"""),

    code("""# 4. Per-part — ResNet embed-diverse on each modality, then weighted fusion
from universeg.final_eval_gli import (
    build_resnet18,
    embed_resnet_slices,
    get_all_support_slices_for_part,
    make_embed_diverse_selector,
    run_volume_segmentation,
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
        sdir = slices_base / f"slices_{mod}"
        pool_sl, pool_mk = get_all_support_slices_for_part(support_ids, sdir, part)
        print(f"  {mod}: pool {len(pool_sl)} slices, infer {len(query_ids)} cases...")
        pool_emb_p = res_embed(pool_sl)
        sel_fn = make_embed_diverse_selector(
            pool_emb_p, pool_mk, config,
            enforce_part_ratio=bool(config.get("enforce_part_ratio_on_final_support", True)),
        )
        for qi, qid in enumerate(query_ids):
            if qi % 25 == 0:
                print(f"    {qid} ({qi+1}/{len(query_ids)})", flush=True)
            mask_key = f"masks_{part}"
            qdata = __import__("universeg.predict_utils", fromlist=["load_case"]).load_case(qid, sdir)
            qslices = [qdata["images"][i] for i in range(len(qdata["images"]))]
            qmasks = [qdata[mask_key][i] for i in range(len(qdata[mask_key]))]
            z_indices = qdata["z_indices"]
            orig_shape = tuple(qdata["original_shape"])
            n = len(qslices)
            pred_128 = np.zeros((128, 128, n), dtype=np.float32)
            for i in range(n):
                from universeg.predict_utils import predict_slice
                si, sm = sel_fn(qslices[i], res_embed, pool_sl)
                pred_128[:, :, i] = predict_slice(model, qslices[i], si, sm, device)
            import cv2
            h, w, d = orig_shape
            pred_vol = np.zeros(orig_shape, dtype=np.float32)
            for j in range(n):
                z = int(z_indices[j])
                pred_vol[:, :, z] = cv2.resize(pred_128[:, :, j], (w, h), interpolation=cv2.INTER_LINEAR)
            part_modality_preds[part][mod][qid] = {
                "pred_128": pred_128,
                "masks": qmasks,
                "z_indices": z_indices,
                "has_gt": np.stack(qmasks).sum() > 0,
            }

fused_part_results = {}
part_dice = {p: {} for p in tumor_parts}
print("\\nFusing modalities per part...")
for part in tumor_parts:
    weights = part_weights[part]
    for qid in query_ids:
        common_z, aligned, masks_al = align_modality_preds(part_modality_preds[part], [m for m in modalities if weights.get(m, 0) > 0], qid)
        fused = fuse_modalities(aligned, weights)
        fused_part_results.setdefault(part, {})[qid] = {
            "pred_128": fused,
            "masks": masks_al,
            "z_indices": common_z,
            "has_gt": np.stack(masks_al).sum() > 0 if masks_al else False,
            "case_id": qid,
        }
        part_dice[part][qid] = compute_dice({qid: fused_part_results[part][qid]}, threshold=dice_threshold)[qid]

for part in tumor_parts:
    vals = [v for v in part_dice[part].values() if v is not None]
    if vals:
        print(f"Part {part} ({part_names[part]}) mean Dice: {np.mean(vals):.4f}")"""),

    code("""# 5. Dice summary tables
print("=" * 72)
print("DICE SUMMARY")
print("=" * 72)

print("\\nWhole tumour (FLAIR, MedSigLIP pool-cluster)")
print(f"  {'case_id':<28} {'Dice':>8}")
for qid in sorted(query_ids, key=lambda q: wt_dice.get(q) or -1, reverse=True)[:15]:
    print(f"  {qid:<28} {wt_dice[qid]:8.4f}" if wt_dice[qid] is not None else f"  {qid:<28} {'N/A':>8}")
print(f"  MEAN: {np.mean(wt_vals):.4f}")

for part in tumor_parts:
    print(f"\\nPart {part} ({part_names[part]}) — fused weights {part_weights[part]}")
    vals = [v for v in part_dice[part].values() if v is not None]
    for qid in query_ids:
        d = part_dice[part].get(qid)
        print(f"  {qid:<28} {d:8.4f}" if d is not None else f"  {qid:<28} {'N/A':>8}")
    if vals:
        print(f"  MEAN: {np.mean(vals):.4f}")

summary = {
    "support_fold": support_fold,
    "query_folds": query_folds,
    "n_support": len(support_ids),
    "n_query": len(query_ids),
    "wt_mean_dice": float(np.mean(wt_vals)),
    "part_mean_dice": {p: float(np.mean([v for v in part_dice[p].values() if v is not None])) for p in tumor_parts},
    "part_weights": part_weights,
}
import json
with open(run_out / "dice_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(f"\\nSaved {run_out / 'dice_summary.json'}")"""),

    code("""# 6. Save predictions
if config.get("save_predictions", True):
    import numpy as np
    for qid in query_ids:
        np.savez_compressed(run_out / f"{qid}_wt_fused.npz", pred_128=wt_results[qid]["pred_128"])
        for part in tumor_parts:
            if part in fused_part_results and qid in fused_part_results[part]:
                np.savez_compressed(
                    run_out / f"{qid}_part{part}_fused.npz",
                    pred_128=fused_part_results[part][qid]["pred_128"],
                )
    with open(run_out / "support_query_ids.txt", "w") as f:
        f.write("support:\\n")
        f.write("\\n".join(support_ids))
        f.write("\\n\\nquery:\\n")
        f.write("\\n".join(query_ids))
    print(f"Predictions saved under {run_out}")"""),

    code("""# 7. Visualize best and worst cases (per part + WT)
import matplotlib.pyplot as plt

n_best = int(config.get("n_viz_best", 3))
n_worst = int(config.get("n_viz_worst", 3))
viz_dir = run_out / "viz"
viz_dir.mkdir(exist_ok=True)


def save_viz(qid, part, result, tag, mod_img=None):
    pred = result["pred_128"]
    masks = result["masks"]
    si = pred.shape[2] // 2
    fig, axs = plt.subplots(1, 4, figsize=(12, 3))
    if mod_img is not None:
        axs[0].imshow(mod_img[si], cmap="gray")
    else:
        axs[0].imshow(np.zeros((128, 128)), cmap="gray")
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
    plt.suptitle(f"{tag} | {qid} part={part} Dice={d:.3f}" if d else f"{tag} | {qid}")
    safe = qid.replace("/", "_")
    fig.savefig(viz_dir / f"{tag}_{part}_{safe}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


# WT
ranked_wt = sorted(query_ids, key=lambda q: wt_dice.get(q) or -1, reverse=True)
for qid in ranked_wt[:n_best]:
    save_viz(qid, "wt", wt_results[qid], "best_wt")
for qid in ranked_wt[-n_worst:]:
    save_viz(qid, "wt", wt_results[qid], "worst_wt")

# Parts
for part in tumor_parts:
    ranked = sorted(query_ids, key=lambda q: part_dice[part].get(q) or -1, reverse=True)
    mod = max(part_weights[part], key=part_weights[part].get)
    sdir = slices_base / f"slices_{mod}"
    for qid in ranked[:n_best]:
        qd = __import__("universeg.predict_utils", fromlist=["load_case"]).load_case(qid, sdir)
        imgs = [qd["images"][i] for i in range(len(qd["images"]))]
        save_viz(qid, part, fused_part_results[part][qid], "best", imgs)
    for qid in ranked[-n_worst:]:
        qd = __import__("universeg.predict_utils", fromlist=["load_case"]).load_case(qid, sdir)
        imgs = [qd["images"][i] for i in range(len(qd["images"]))]
        save_viz(qid, part, fused_part_results[part][qid], "worst", imgs)

print(f"Visualizations saved to {viz_dir}")"""),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
    "cells": cells,
}
OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"Wrote {OUT}")
