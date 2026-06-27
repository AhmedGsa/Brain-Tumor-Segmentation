"""Generate universeg-predict-parts-embed-diverse-multimodal-fusion-weights.ipynb"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "03-tumor-parts" / "universeg-predict-parts-embed-diverse-multimodal-fusion-weights.ipynb"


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


CELL_2 = r'''
# 2. Shared models, helpers, and fusion-weight utilities
import csv
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from datetime import datetime

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

for _d in (Path.cwd().resolve(), Path.cwd().resolve().parent):
    _p = _d / "ensure_repo_path.py"
    if _p.is_file():
        exec(compile(_p.read_text(encoding="utf-8"), str(_p), "exec"))
        break

from universeg.predict_utils import (
    load_model,
    load_case,
    get_all_support_slices_for_part,
    predict_slice,
    compute_dice,
)


def build_embedder(cfg, device):
    from torchvision import models

    backend = cfg.get("embedding_backend", "resnet18_imagenet")
    if backend == "resnet18_imagenet":
        w = models.ResNet18_Weights.IMAGENET1K_V1
        net = models.resnet18(weights=w)
    elif backend == "resnet18_random":
        net = models.resnet18(weights=None)
    else:
        raise ValueError(f"Unknown embedding_backend: {backend}")
    net.fc = nn.Identity()
    net.eval().to(device)
    path = cfg.get("embedding_weights_path")
    if path:
        sd = torch.load(path, map_location=device)
        net.load_state_dict(sd, strict=False)
    return net


@torch.no_grad()
def embed_slices_list(slices_list, net, device, batch_size, img_size):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    chunks = []
    n = len(slices_list)
    for i in range(0, n, batch_size):
        part = slices_list[i : i + batch_size]
        bt = len(part)
        batch = torch.empty(bt, 3, img_size, img_size, device=device, dtype=torch.float32)
        for j, s in enumerate(part):
            t = torch.from_numpy(np.asarray(s, dtype=np.float32))
            if t.ndim == 2:
                t = t.unsqueeze(0)
            t = t.repeat(3, 1, 1).clamp(0.0, 1.0)
            t = F.interpolate(
                t.unsqueeze(0), size=(img_size, img_size), mode="bilinear", align_corners=False
            ).squeeze(0)
            batch[j] = t
        batch = (batch - mean) / std
        e = net(batch)
        e = F.normalize(e, dim=1, eps=1e-12)
        chunks.append(e.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 512), dtype=np.float32)


def pick_balanced_from_candidates(cand_idx, sims, support_masks, k, min_part_ratio, min_part_pixels):
    cand = np.asarray(list(cand_idx), dtype=int)
    if cand.size == 0:
        return []
    cand = cand[np.argsort(sims[cand])[::-1]]
    if min_part_ratio is None or float(min_part_ratio) <= 0:
        return cand[: min(k, len(cand))].tolist()
    with_part = [i for i in cand.tolist() if np.asarray(support_masks[i]).sum() > min_part_pixels]
    without_part = [i for i in cand.tolist() if i not in with_part]
    n_with_want = max(0, int(round(k * float(min_part_ratio))))
    n_other_want = k - n_with_want
    sel = []
    if with_part and n_with_want > 0:
        t = np.array(with_part, dtype=int)
        t = t[np.argsort(sims[t])[::-1]]
        sel.extend(t[: min(n_with_want, len(t))].tolist())
    if without_part and n_other_want > 0:
        n = np.array(without_part, dtype=int)
        n = n[np.argsort(sims[n])[::-1]]
        sel.extend(n[: min(n_other_want, len(n))].tolist())
    sel = np.array(sel, dtype=int)
    if sel.size == 0:
        return []
    sel = sel[np.argsort(sims[sel])[::-1]]
    return sel[: min(k, len(sel))].tolist()


def finalize_support_part_ratio(selected, sims, order, support_masks, k, min_part_ratio, min_part_pixels):
    if min_part_ratio is None or float(min_part_ratio) <= 0:
        return list(dict.fromkeys(selected))[:k]

    def has_part(i):
        return float(np.asarray(support_masks[i]).sum()) > min_part_pixels

    k = int(k)
    target_w = max(0, int(round(float(min_part_ratio) * k)))
    target_wo = max(0, k - target_w)
    order_list = [int(x) for x in np.asarray(order).ravel()]
    prioritized = list(dict.fromkeys(list(selected) + order_list))

    def pick(candidates, pool, cap, need_has_part, taken=None):
        out = []
        taken = set() if taken is None else set(taken)
        for i in candidates:
            if len(out) >= cap or i in taken:
                continue
            if has_part(i) != need_has_part:
                continue
            out.append(i)
            taken.add(i)
        if len(out) < cap:
            for i in pool:
                if len(out) >= cap or i in taken:
                    continue
                if has_part(i) != need_has_part:
                    continue
                out.append(i)
                taken.add(i)
        return out

    final_w = pick(prioritized, order_list, target_w, True, None)
    used = set(final_w)
    final_wo = pick(prioritized, order_list, target_wo, False, used)
    used.update(final_wo)
    final = final_w + final_wo
    if len(final) < k:
        for i in order_list:
            if len(final) >= k or i in used:
                continue
            final.append(i)
            used.add(i)
    return final[:k]


def make_select_support(pool_emb, pool_slices, pool_masks):
    def embedding_sims_for_query(query_slice):
        q = embed_slices_list([query_slice], embed_net, EMBED_DEVICE, 1, embed_image_size)[0]
        return (pool_emb @ q.astype(np.float32)).astype(np.float32)

    def select_support_embed_diverse(query_slice, return_meta=False):
        k = int(n_closest)
        M = int(diversity_candidate_count)
        mss = max(1, min(int(min_support_slices), k))

        sims = embedding_sims_for_query(query_slice)
        order = np.argsort(sims)[::-1]

        if max_cosine_distance is None:
            eligible = order
            eligible_set = None
        else:
            min_sim = 1.0 - float(max_cosine_distance)
            eligible = order[sims[order] >= min_sim]
            eligible_set = set(map(int, eligible.tolist()))

        cand = pick_balanced_from_candidates(
            eligible, sims, pool_masks, M, min_tumor_ratio, min_tumor_pixels
        )
        cand_set = set(cand)
        if len(cand) < M:
            for i in order:
                ii = int(i)
                if ii in cand_set:
                    continue
                cand.append(ii)
                cand_set.add(ii)
                if len(cand) >= M:
                    break
        if len(cand) == 0:
            cand = [int(order[0])]

        cand_arr = np.array(cand, dtype=int)
        X = pool_emb[cand_arr].astype(np.float64)
        Xs = StandardScaler().fit_transform(X)
        n_clust = min(k, len(cand))
        km = KMeans(n_clusters=n_clust, n_init=kmeans_n_init, random_state=kmeans_random_state)
        labels = km.fit_predict(Xs)

        selected = []
        for c in range(n_clust):
            members = [cand[j] for j in np.where(labels == c)[0]]
            if members:
                selected.append(int(max(members, key=lambda i: float(sims[i]))))
        selected = list(dict.fromkeys(selected))

        sel_set = set(selected)
        if len(selected) < mss:
            for i in order:
                ii = int(i)
                if ii in sel_set:
                    continue
                selected.append(ii)
                sel_set.add(ii)
                if len(selected) >= mss:
                    break

        if len(selected) > k:
            sel_arr = np.array(selected, dtype=int)
            selected = sel_arr[np.argsort(sims[sel_arr])[::-1]][:k].tolist()

        if enforce_part_ratio_on_final_support:
            selected = finalize_support_part_ratio(
                selected, sims, order, pool_masks, k, min_tumor_ratio, min_tumor_pixels
            )

        supp_imgs = [pool_slices[i] for i in selected]
        supp_masks = [pool_masks[i] for i in selected]
        if not return_meta:
            return supp_imgs, supp_masks
        n_final_with_part = sum(
            1 for i in selected if float(np.asarray(pool_masks[i]).sum()) > min_tumor_pixels
        )
        meta = {
            "pool_indices": selected,
            "n_final_with_part": int(n_final_with_part),
            "k_final": len(selected),
        }
        return meta, supp_imgs, supp_masks

    return select_support_embed_diverse


def run_segmentation_for_part_modality(part, modality, verbose=True):
    """Few-shot inference for one part on one MRI sequence."""
    base = slices_base / f"slices_{modality}"
    mask_key = f"masks_{part}"
    pool_slices, pool_masks = get_all_support_slices_for_part(support_case_ids, base, part)
    pool_emb = embed_slices_list(pool_slices, embed_net, EMBED_DEVICE, embed_batch_size, embed_image_size)
    select_support = make_select_support(pool_emb, pool_slices, pool_masks)

    if verbose:
        print(f"  [{modality}] pool={len(pool_slices)} slices, emb={pool_emb.shape}")

    results = {}
    for qid in query_case_ids:
        if verbose:
            print(f"    {qid}...", end=" ", flush=True)
        qdata = load_case(qid, base)
        if mask_key not in qdata:
            raise KeyError(f'Case {qid} has no "{mask_key}" in {base}')
        qslices = [qdata["images"][i] for i in range(len(qdata["images"]))]
        qmasks = [qdata[mask_key][i] for i in range(len(qdata[mask_key]))]
        z_indices = [int(x) for x in qdata["z_indices"]]
        orig_shape = tuple(qdata["original_shape"])
        n_slices = len(qslices)

        pred_128 = np.zeros((128, 128, n_slices), dtype=np.float32)
        for i in range(n_slices):
            supp_imgs, supp_masks = select_support(qslices[i])
            if n_previous >= 1 and i >= 1:
                supp_imgs = supp_imgs + [qslices[i - 1]]
                supp_masks = supp_masks + [pred_128[:, :, i - 1]]
            if n_previous >= 2 and i >= 2:
                supp_imgs = supp_imgs + [qslices[i - 2]]
                supp_masks = supp_masks + [pred_128[:, :, i - 2]]
            pred_128[:, :, i] = predict_slice(model, qslices[i], supp_imgs, supp_masks, device)

        h, w, d = orig_shape
        pred_vol = np.zeros(orig_shape, dtype=np.float32)
        for j in range(n_slices):
            z = int(z_indices[j])
            pred_vol[:, :, z] = cv2.resize(pred_128[:, :, j], (w, h), interpolation=cv2.INTER_LINEAR)

        has_gt = np.stack(qmasks).sum() > 0
        results[qid] = {
            "pred_128": pred_128,
            "pred_vol": pred_vol,
            "masks": qmasks,
            "images": qslices,
            "z_indices": z_indices,
            "original_shape": orig_shape,
            "has_gt": has_gt,
            "part": part,
            "modality": modality,
        }
        if verbose:
            print("done")
    return results


def iter_fusion_weight_dicts(modalities, step=0.1, include_uniform=True):
    """Yield dicts {mod: weight} with non-negative weights summing to 1."""
    n = int(round(1.0 / step))
    if n < 1:
        raise ValueError("fusion_weight_step must be <= 1.0")
    seen = set()

    def add_tuple(t):
        t = tuple(round(float(x), 6) for x in t)
        if t in seen:
            return
        if abs(sum(t) - 1.0) > 1e-6:
            return
        seen.add(t)
        return dict(zip(modalities, t))

    for i in range(len(modalities)):
        one_hot = [1.0 if j == i else 0.0 for j in range(len(modalities))]
        d = add_tuple(tuple(one_hot))
        if d is not None:
            yield d

    if include_uniform:
        u = 1.0 / len(modalities)
        d = add_tuple(tuple([u] * len(modalities)))
        if d is not None:
            yield d

    for a in range(n + 1):
        for b in range(n + 1 - a):
            for c in range(n + 1 - a - b):
                d_val = n - a - b - c
                if len(modalities) == 4:
                    t = (a / n, b / n, c / n, d_val / n)
                else:
                    continue
                out = add_tuple(t)
                if out is not None:
                    yield out


def align_fused_results(preds_by_mod, modalities, weights, qid):
    """Build one results[qid] entry with fused pred_128 on common z_indices."""
    ref_mod = modalities[0]
    z_sets = []
    for m in modalities:
        z_sets.append(set(int(z) for z in preds_by_mod[m][qid]["z_indices"]))
    common_z = sorted(set.intersection(*z_sets))
    if not common_z:
        raise ValueError(f"{qid}: no common z_indices across modalities")

    n = len(common_z)
    fused_pred = np.zeros((128, 128, n), dtype=np.float32)
    masks_aligned = []
    images_aligned = []

    for m in modalities:
        w = float(weights.get(m, 0.0))
        if w <= 0.0:
            continue
        d = preds_by_mod[m][qid]
        z_list = [int(z) for z in d["z_indices"]]
        z_to_j = {z: j for j, z in enumerate(z_list)}
        for out_i, z in enumerate(common_z):
            j = z_to_j[z]
            fused_pred[:, :, out_i] += w * d["pred_128"][:, :, j]
            if m == ref_mod:
                masks_aligned.append(d["masks"][j])
                images_aligned.append(d["images"][j])

    has_gt = np.stack(masks_aligned).sum() > 0 if masks_aligned else False
    return {
        "pred_128": fused_pred,
        "masks": masks_aligned,
        "images": images_aligned,
        "z_indices": common_z,
        "has_gt": has_gt,
        "weights": dict(weights),
    }


def fuse_all_cases(preds_by_mod, modalities, weights):
    fused = {}
    for qid in query_case_ids:
        fused[qid] = align_fused_results(preds_by_mod, modalities, weights, qid)
    return fused


def mean_dice_from_results(results, threshold=None):
    thr = fusion_threshold if threshold is None else threshold
    dice = compute_dice(results, threshold=thr)
    vals = [v for v in dice.values() if v is not None]
    return (float(np.mean(vals)) if vals else None), dice


def search_best_weights(part, preds_by_mod, step=None, top_k_print=20):
    step = fusion_weight_step if step is None else step
    combos = list(iter_fusion_weight_dicts(fusion_modalities, step=step, include_uniform=include_uniform_weights))
    print(f"  Weight combinations to evaluate: {len(combos)}")

    ranked = []
    for i, wdict in enumerate(combos):
        fused = fuse_all_cases(preds_by_mod, fusion_modalities, wdict)
        mean_d, dice = mean_dice_from_results(fused)
        ranked.append((mean_d if mean_d is not None else -1.0, wdict, dice))
        if (i + 1) % 50 == 0:
            print(f"    ... {i + 1}/{len(combos)}", flush=True)

    ranked.sort(key=lambda x: x[0], reverse=True)
    best_mean, best_w, best_dice = ranked[0]

    print(f"\n  Top {top_k_print} weight blends (mean Dice over query cases):")
    for rank, (md, wdict, _) in enumerate(ranked[:top_k_print], start=1):
        wstr = ", ".join(f"{m}={wdict[m]:.2f}" for m in fusion_modalities)
        print(f"    #{rank:2d}  mean Dice={md:.4f}  |  {wstr}")

    print(f"\n  BEST part {part}: mean Dice={best_mean:.4f}")
  wstr = ", ".join(f"{m}={best_w[m]:.2f}" for m in fusion_modalities)
    print(f"         weights: {wstr}")
    return ranked, best_w, best_mean, best_dice


EMBED_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
embed_net = build_embedder(config, EMBED_DEVICE)
model, device = load_model(config["checkpoint"])
print(f"Embedding model on {EMBED_DEVICE}")
print(f"UniverSeg loaded ({device})")

# Caches filled by per-part cells
preds_cache = {}  # part -> {modality -> results}
weight_search_ranked = {}
best_weights_per_part = {}
best_fused_results_per_part = {}
'''

# Fix typo in search_best_weights - extra space before wstr
CELL_2 = CELL_2.replace(
    '    print(f"\\n  BEST part {part}: mean Dice={best_mean:.4f}")\n  wstr = ',
    '    print(f"\\n  BEST part {part}: mean Dice={best_mean:.4f}")\n    wstr = ',
)

PART_CELL_TEMPLATE = '''
# Part {part} — {pname} (masks_{part})
PART = "{part}"
pname = part_names[PART]
SEP = "=" * 72
print(f"\\n{{SEP}}")
print(f"PART {{PART}} ({{pname}}) — run all sequences + weight search")
print(f"{{SEP}}")

preds_by_mod = {{}}
for mod in fusion_modalities:
    print(f"\\n--- Inference: part {{PART}}, modality {{mod}} ---")
    preds_by_mod[mod] = run_segmentation_for_part_modality(PART, mod, verbose=True)

preds_cache[PART] = preds_by_mod

# Per-modality Dice (single-sequence baseline)
print(f"\\n--- Single-modality Dice (part {{PART}}) ---")
for mod in fusion_modalities:
    md, dice = mean_dice_from_results(preds_by_mod[mod])
    print(f"  {{mod}}: mean Dice={{md:.4f}}" if md is not None else f"  {{mod}}: no GT")

ranked, best_w, best_mean, best_dice = search_best_weights(PART, preds_by_mod)
weight_search_ranked[PART] = ranked
best_weights_per_part[PART] = best_w
best_fused_results_per_part[PART] = fuse_all_cases(preds_by_mod, fusion_modalities, best_w)

print(f"\\nPer-case Dice with best fusion weights:")
for qid, d in sorted(best_dice.items()):
    print(f"  {{qid}}: {{d:.4f}}" if d is not None else f"  {{qid}}: N/A")
'''

SUMMARY_CELL = r'''
# 6. Summary — best fusion weights per part + optional save
import numpy as np
from pathlib import Path
from datetime import datetime

print("\n" + "=" * 72)
print("SUMMARY — best modality fusion weights per tumor part")
print("=" * 72)

for part in tumor_parts:
    if part not in best_weights_per_part:
        print(f"  Part {part}: not run (execute the part cell first)")
        continue
    bw = best_weights_per_part[part]
    ranked = weight_search_ranked[part]
    best_mean = ranked[0][0]
    wstr = ", ".join(f"{m}={bw[m]:.2f}" for m in fusion_modalities)
    print(f"  Part {part} ({part_names.get(part, part)}): mean Dice={best_mean:.4f}  |  {wstr}")

base_out = Path(config.get("output_dir", "./output_parts_embed_diverse_multimodal_fusion_weights"))
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
out_dir = base_out / "history" / timestamp
out_dir.mkdir(parents=True, exist_ok=True)
print(f"\nOutput folder: {out_dir}")

if config.get("save_weight_search_csv", True):
    for part in tumor_parts:
        if part not in weight_search_ranked:
            continue
        csv_path = out_dir / f"weight_search_part{part}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            header = ["mean_dice"] + [f"w_{m}" for m in fusion_modalities]
            w.writerow(header)
            for mean_d, wdict, _ in weight_search_ranked[part]:
                row = [f"{mean_d:.6f}"] + [f"{wdict[m]:.4f}" for m in fusion_modalities]
                w.writerow(row)
        print(f"  Saved {csv_path.name}")

if config.get("save_predictions", False):
    for part in tumor_parts:
        if part not in best_fused_results_per_part:
            continue
        for qid, data in best_fused_results_per_part[part].items():
            np.savez_compressed(
                out_dir / f"{qid}_part{part}_fused_best.npz",
                pred_128=data["pred_128"],
                weights=np.array([best_weights_per_part[part][m] for m in fusion_modalities]),
                fusion_modalities=np.array(fusion_modalities),
            )
    print(f"  Fused best predictions saved under {out_dir}")

with open(out_dir / "best_fusion_weights.txt", "w", encoding="utf-8") as f:
    f.write(f"fusion_weight_step: {fusion_weight_step}\n")
    f.write(f"fusion_modalities: {fusion_modalities}\n")
    for part in tumor_parts:
        if part in best_weights_per_part:
            f.write(f"\npart {part} ({part_names.get(part, part)}):\n")
            for m in fusion_modalities:
                f.write(f"  {m}: {best_weights_per_part[part][m]:.4f}\n")
print("Done.")
'''

cells = [
    md(
        """# UniverSeg – Per-part weighted fusion across MRI sequences

For each BraTS part **1 / 2 / 4**:

1. Run few-shot segmentation (embed-diverse + ResNet) on **t1, t2, flair, t1ce** separately.
2. Fuse the four probability maps with weights **w_t1 + w_t2 + w_flair + w_t1ce = 1**.
3. Grid-search weight combinations and report **mean Dice** to find the best blend per part.

Same support-selection flow as `universeg-predict-parts-embed-diverse-multimodal.ipynb`.

Edit `configs/config-parts-embed-diverse-multimodal-fusion-weights.yaml`, then run cells **1 → 2 → 3/4/5** (one cell per tumor part)."""
    ),
]

cells.append(code("""# 1. Load configuration
import yaml
from pathlib import Path

for _d in (Path.cwd().resolve(), Path.cwd().resolve().parent):
    _p = _d / "ensure_repo_path.py"
    if _p.is_file():
        exec(compile(_p.read_text(encoding="utf-8"), str(_p), "exec"))
        break

from universeg.predict_utils import repo_root, resolve_config_paths

ROOT = repo_root()
CFG_PATH = ROOT / "configs" / "config-parts-embed-diverse-multimodal-fusion-weights.yaml"
with open(CFG_PATH) as f:
    config = yaml.safe_load(f)

resolve_config_paths(config, ROOT)

ewp = config.get("embedding_weights_path")
if ewp:
    p = Path(ewp)
    if not p.is_absolute():
        config["embedding_weights_path"] = str((ROOT / p).resolve())

n_closest = int(config.get("n_closest", 30))
n_previous = int(config.get("n_previous", 0))
min_tumor_ratio = config.get("min_tumor_ratio")
min_tumor_pixels = int(config.get("min_tumor_pixels", 50))
min_support_slices = int(config.get("min_support_slices", min(10, n_closest)))
max_cosine_distance = config.get("max_cosine_distance", None)
diversity_candidate_count = int(config.get("diversity_candidate_count", 100))
kmeans_random_state = int(config.get("kmeans_random_state", 0))
kmeans_n_init = int(config.get("kmeans_n_init", 10))
embed_batch_size = int(config.get("embed_batch_size", 32))
embed_image_size = int(config.get("embed_image_size", 224))
enforce_part_ratio_on_final_support = config.get("enforce_part_ratio_on_final_support", True)
fusion_threshold = float(config.get("fusion_threshold", 0.5))
fusion_weight_step = float(config.get("fusion_weight_step", 0.1))
include_uniform_weights = bool(config.get("include_uniform_weights", True))

min_support_slices = max(1, min(min_support_slices, n_closest))
diversity_candidate_count = max(n_closest, diversity_candidate_count)

tumor_parts = [str(p) for p in config.get("tumor_parts", ["1", "2", "4"])]
fusion_modalities = [str(m) for m in config.get("fusion_modalities", ["t1", "t2", "flair", "t1ce"])]
slices_base = Path(config["slices_base"])

support_case_ids = list(config["support_case_ids"])
query_case_ids = config.get("query_patient_ids") or config.get("query_case_ids")
if not query_case_ids:
    raise ValueError("Config needs query_patient_ids or query_case_ids")

part_names = {"1": "necrosis", "2": "edema", "4": "enhancing"}

print("Configuration (per-part multi-sequence fusion weights):")
print(f"  tumor_parts: {tumor_parts}")
print(f"  fusion_modalities: {fusion_modalities}")
print(f"  fusion_weight_step: {fusion_weight_step}")
print(f"  embedding_backend: {config.get('embedding_backend')}")
print(f"  n_closest: {n_closest}  |  diversity_candidate_count: {diversity_candidate_count}")
print(f"  support cases: {len(support_case_ids)}  |  query cases: {len(query_case_ids)}")"""))

cells.append(code(CELL_2))

for part, pname in [("1", "necrosis"), ("2", "edema"), ("4", "enhancing")]:
    cells.append(code(PART_CELL_TEMPLATE.format(part=part, pname=pname)))

cells.append(code(SUMMARY_CELL))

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
print(f"Wrote {OUT} ({len(cells)} cells)")
