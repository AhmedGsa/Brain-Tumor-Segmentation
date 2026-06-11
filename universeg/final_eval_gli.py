"""Final evaluation pipeline: GLI slicing, WT MedSigLIP pool-cluster, per-part fused inference."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import cv2
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from universeg.predict_utils import (
    compute_dice,
    get_all_support_slices,
    get_all_support_slices_for_part,
    load_case,
    load_model,
    predict_slice,
)

SLICE_SIZE = (128, 128)
MODALITIES_DEFAULT = ["t1", "t2", "flair", "t1ce"]

# BraTS2023-GLI NIfTI suffixes (canonical keys stay t1/t2/flair/t1ce for fusion config).
MODALITY_NIFTI_SUFFIXES: dict[str, tuple[str, ...]] = {
    "t1": ("t1n", "t1"),
    "t1ce": ("t1c", "t1ce"),
    "t2": ("t2w", "t2"),
    "flair": ("t2f", "flair"),
}


# ---------------------------------------------------------------------------
# Folds
# ---------------------------------------------------------------------------


def load_umap_folds(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_fold_split(folds_data: dict, support_fold: int, query_folds: list[int]) -> tuple[list[str], list[str]]:
    """Support = patients listed in folds[support_fold]; query = all patients in query_folds."""
    sf = int(support_fold)
    qf = {int(x) for x in query_folds}
    p2f = folds_data["patient_to_fold"]
    support_key = f"fold_{sf}"
    if support_key not in folds_data.get("folds", {}):
        support_ids = [pid for pid, fd in p2f.items() if int(fd) == sf]
    else:
        support_ids = list(folds_data["folds"][support_key]["support_patients"])
    query_ids = sorted(pid for pid, fd in p2f.items() if int(fd) in qf)
    overlap = set(support_ids) & set(query_ids)
    if overlap:
        raise ValueError(f"Support/query overlap ({len(overlap)} patients): check fold IDs")
    return support_ids, query_ids


def discover_case_dirs(raw_data_dir: Path, patient_ids: list[str]) -> dict[str, Path]:
    raw_data_dir = Path(raw_data_dir)
    found = {}
    missing = []
    for pid in patient_ids:
        p = raw_data_dir / pid
        if p.is_dir():
            found[pid] = p
        else:
            missing.append(pid)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} case folders missing under {raw_data_dir}, e.g. {missing[:3]}"
        )
    return found


# ---------------------------------------------------------------------------
# Slicing (GLI NIfTI -> npz)
# ---------------------------------------------------------------------------


def _extract_slices(volume, mask, min_nonzero_ratio=0.10):
    slices, labels, z_indices = [], [], []
    for z in range(volume.shape[2]):
        slab = volume[:, :, z]
        if slab.max() <= 0:
            continue
        if (slab > 0).sum() / slab.size < min_nonzero_ratio:
            continue
        slices.append(slab.copy())
        labels.append((mask[:, :, z] > 0).astype(np.float32))
        z_indices.append(z)
    return slices, labels, z_indices


def _preprocess_image(slice_2d, size=SLICE_SIZE):
    s = np.nan_to_num(np.asarray(slice_2d, dtype=np.float32))
    s = (s - s.min()) / (np.ptp(s) + 1e-8)
    return cv2.resize(s, size).astype(np.float32)


def _preprocess_mask(mask_2d, size=SLICE_SIZE):
    m = (np.asarray(mask_2d) > 0).astype(np.float32)
    return cv2.resize(m, size, interpolation=cv2.INTER_NEAREST).astype(np.float32)


def _pick_et_label(seg: np.ndarray) -> int:
    """
    Internal ET mask key stays masks_4 for compatibility.
    BraTS2023-GLI often uses ET label 3; older BraTS uses 4.
    """
    has4 = bool(np.any(seg == 4))
    has3 = bool(np.any(seg == 3))
    if has4:
        return 4
    if has3:
        return 3
    return 4


def _nifti_filenames(case_id: str, suffix: str) -> tuple[str, str]:
    """BraTS2023-GLI uses hyphens; legacy BraTS often uses underscores."""
    return (f"{case_id}-{suffix}.nii.gz", f"{case_id}_{suffix}.nii.gz")


def find_modality_nifti(case_dir: Path, modality: str) -> Path | None:
    case_id = case_dir.name
    suffixes = MODALITY_NIFTI_SUFFIXES.get(modality, (modality,))
    for suf in suffixes:
        for name in _nifti_filenames(case_id, suf):
            path = case_dir / name
            if path.is_file():
                return path
    return None


def find_seg_nifti(case_dir: Path) -> Path | None:
    case_id = case_dir.name
    for name in _nifti_filenames(case_id, "seg"):
        path = case_dir / name
        if path.is_file():
            return path
    return None


def process_gli_case(case_dir: Path, modality: str, min_nonzero_ratio: float = 0.10):
    img_path = find_modality_nifti(case_dir, modality)
    if img_path is None:
        return None
    seg_path = find_seg_nifti(case_dir)
    volume = nib.load(img_path).get_fdata()
    if seg_path is not None:
        seg = nib.load(seg_path).get_fdata()
        binary = (seg > 0).astype(np.uint8)
        et_label = _pick_et_label(seg)
    else:
        seg = np.zeros(volume.shape, dtype=np.float32)
        binary = np.zeros(volume.shape, dtype=np.uint8)
        et_label = 4

    slices_raw, labels_raw, z_indices = _extract_slices(volume, binary, min_nonzero_ratio)
    if not slices_raw:
        return None
    images = np.stack([_preprocess_image(s) for s in slices_raw], axis=0)
    masks = np.stack([_preprocess_mask(m) for m in labels_raw], axis=0)
    n = len(z_indices)
    masks_1 = np.zeros((n, 128, 128), dtype=np.float32)
    masks_2 = np.zeros((n, 128, 128), dtype=np.float32)
    masks_4 = np.zeros((n, 128, 128), dtype=np.float32)
    for i, z in enumerate(z_indices):
        masks_1[i] = _preprocess_mask(seg[:, :, z] == 1)
        masks_2[i] = _preprocess_mask(seg[:, :, z] == 2)
        masks_4[i] = _preprocess_mask(seg[:, :, z] == et_label)
    return {
        "images": images,
        "masks": masks,
        "masks_1": masks_1,
        "masks_2": masks_2,
        "masks_4": masks_4,
        "z_indices": np.array(z_indices, dtype=np.int32),
        "original_shape": np.array(volume.shape, dtype=np.int32),
    }


def save_slice_npz(data: dict, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        images=data["images"],
        masks=data["masks"],
        masks_1=data["masks_1"],
        masks_2=data["masks_2"],
        masks_4=data["masks_4"],
        z_indices=data["z_indices"],
        original_shape=data["original_shape"],
    )


def validate_slice_npzs(
    patient_ids: list[str],
    slices_base: Path,
    modalities: list[str],
) -> dict[str, list[str]]:
    """Return {modality: case_ids with no .npz on disk}."""
    missing: dict[str, list[str]] = {m: [] for m in modalities}
    base = Path(slices_base)
    for pid in patient_ids:
        for mod in modalities:
            if not (base / f"slices_{mod}" / f"{pid}.npz").is_file():
                missing[mod].append(pid)
    return missing


def assert_slices_ready(
    patient_ids: list[str],
    slices_base: Path,
    modalities: list[str],
) -> None:
    missing = validate_slice_npzs(patient_ids, slices_base, modalities)
    bad = {m: ids for m, ids in missing.items() if ids}
    if not bad:
        return
    lines = [f"  {m}: {len(ids)} missing (e.g. {ids[:3]})" for m, ids in bad.items()]
    raise FileNotFoundError(
        "Slice NPZs missing under slices_base. Re-run the slicing cell with "
        "skip_existing_slices: false after pulling the latest code.\n" + "\n".join(lines)
    )


def run_multimodal_slicing(
    case_dirs: dict[str, Path],
    slices_base: Path,
    modalities: list[str],
    *,
    min_nonzero_ratio: float = 0.10,
    skip_existing: bool = True,
    verbose: bool = True,
) -> dict[str, int]:
    stats = {m: 0 for m in modalities}
    no_nifti: dict[str, list[str]] = {m: [] for m in modalities}
    no_slices: dict[str, list[str]] = {m: [] for m in modalities}
    patient_list = sorted(case_dirs.keys())
    for i, pid in enumerate(patient_list):
        if verbose and i % 20 == 0:
            print(f"  slicing {i+1}/{len(patient_list)}...", flush=True)
        cdir = case_dirs[pid]
        for mod in modalities:
            out = Path(slices_base) / f"slices_{mod}" / f"{pid}.npz"
            if skip_existing and out.is_file():
                stats[mod] += 1
                continue
            if find_modality_nifti(cdir, mod) is None:
                no_nifti[mod].append(pid)
                continue
            data = process_gli_case(cdir, mod, min_nonzero_ratio)
            if data is not None:
                save_slice_npz(data, out)
                stats[mod] += 1
            else:
                no_slices[mod].append(pid)
    if verbose:
        for mod in modalities:
            if no_nifti[mod]:
                print(
                    f"  {mod}: {len(no_nifti[mod])} cases — no NIfTI found "
                    f"(e.g. {no_nifti[mod][:2]})",
                    flush=True,
                )
            if no_slices[mod]:
                print(
                    f"  {mod}: {len(no_slices[mod])} cases — NIfTI ok but no valid slices "
                    f"(e.g. {no_slices[mod][:2]})",
                    flush=True,
                )
    return stats


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


@torch.no_grad()
def embed_resnet_slices(slices_list, net, device, batch_size=32, img_size=224):
    from torchvision import models

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    chunks = []
    for i in range(0, len(slices_list), batch_size):
        part = slices_list[i : i + batch_size]
        batch = torch.empty(len(part), 3, img_size, img_size, device=device)
        for j, s in enumerate(part):
            t = torch.from_numpy(np.asarray(s, dtype=np.float32))
            if t.ndim == 2:
                t = t.unsqueeze(0)
            t = t.repeat(3, 1, 1).clamp(0, 1)
            t = F.interpolate(t.unsqueeze(0), size=(img_size, img_size), mode="bilinear", align_corners=False).squeeze(0)
            batch[j] = t
        batch = (batch - mean) / std
        e = net(batch)
        e = F.normalize(e, dim=1, eps=1e-12)
        chunks.append(e.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 512), np.float32)


def build_resnet18(device):
    from torchvision import models

    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.eval().to(device)
    return net


def build_medsiglip(cfg: dict, device: torch.device):
    from transformers import AutoModel, AutoProcessor

    model_id = cfg.get("medsiglip_model_id", "google/medsiglip-448")
    use_fp16 = bool(cfg.get("medsiglip_fp16", True)) and device.type == "cuda"
    dtype = torch.float16 if use_fp16 else torch.float32
    token = cfg.get("hf_token") or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    kw = {"token": token} if token else {}
    model = AutoModel.from_pretrained(model_id, torch_dtype=dtype, **kw)
    processor = AutoProcessor.from_pretrained(model_id, **kw)
    model.eval().to(device)
    return model, processor, dtype


@torch.no_grad()
def embed_medsiglip_slices(slices_list, model, processor, device, dtype, batch_size, img_size):
    from PIL import Image

    chunks = []
    for i in range(0, len(slices_list), batch_size):
        part = slices_list[i : i + batch_size]
        pil = []
        for s in part:
            arr8 = (np.clip(np.asarray(s, dtype=np.float32), 0, 1) * 255).astype(np.uint8)
            if arr8.ndim == 2:
                arr8 = np.stack([arr8] * 3, axis=-1)
            pil.append(Image.fromarray(arr8, mode="RGB"))
        inputs = processor(images=pil, return_tensors="pt")
        pv = inputs["pixel_values"].to(device=device, dtype=dtype)
        out = model.get_image_features(pixel_values=pv)
        if torch.is_tensor(out):
            feats = out
        elif hasattr(out, "image_embeds") and out.image_embeds is not None:
            feats = out.image_embeds
        elif hasattr(out, "pooler_output") and out.pooler_output is not None:
            feats = out.pooler_output
        else:
            feats = out.last_hidden_state[:, 0]
        feats = F.normalize(feats.float(), dim=1, eps=1e-12)
        chunks.append(feats.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


# ---------------------------------------------------------------------------
# Support selection
# ---------------------------------------------------------------------------


def pick_balanced(cand_idx, sims, support_masks, k, min_ratio, min_pixels):
    cand = np.asarray(list(cand_idx), dtype=int)
    if cand.size == 0:
        return []
    cand = cand[np.argsort(sims[cand])[::-1]]
    if min_ratio is None or float(min_ratio) <= 0:
        return cand[: min(k, len(cand))].tolist()
    with_m = [i for i in cand.tolist() if np.asarray(support_masks[i]).sum() > min_pixels]
    without_m = [i for i in cand.tolist() if i not in with_m]
    n_w = max(0, int(round(k * float(min_ratio))))
    n_o = k - n_w
    sel = []
    if with_m and n_w > 0:
        t = np.array(with_m, dtype=int)
        t = t[np.argsort(sims[t])[::-1]]
        sel.extend(t[: min(n_w, len(t))].tolist())
    if without_m and n_o > 0:
        n = np.array(without_m, dtype=int)
        n = n[np.argsort(sims[n])[::-1]]
        sel.extend(n[: min(n_o, len(n))].tolist())
    sel = np.array(sel, dtype=int)
    if sel.size == 0:
        return []
    sel = sel[np.argsort(sims[sel])[::-1]]
    return sel[: min(k, len(sel))].tolist()


def finalize_part_ratio(selected, sims, order, support_masks, k, min_ratio, min_pixels):
    if min_ratio is None or float(min_ratio) <= 0:
        return list(dict.fromkeys(selected))[:k]

    def has_m(i):
        return float(np.asarray(support_masks[i]).sum()) > min_pixels

    k = int(k)
    tw = max(0, int(round(float(min_ratio) * k)))
    to = max(0, k - tw)
    order_list = [int(x) for x in np.asarray(order).ravel()]
    prio = list(dict.fromkeys(list(selected) + order_list))

    def pick(cands, pool, cap, need, taken=None):
        out = []
        taken = set() if taken is None else set(taken)
        for i in cands:
            if len(out) >= cap or i in taken or has_m(i) != need:
                continue
            out.append(i)
            taken.add(i)
        for i in pool:
            if len(out) >= cap or i in taken or has_m(i) != need:
                continue
            out.append(i)
            taken.add(i)
        return out

    fw = pick(prio, order_list, tw, True, None)
    used = set(fw)
    fo = pick(prio, order_list, to, False, used)
    final = fw + fo
    if len(final) < k:
        for i in order_list:
            if len(final) >= k or i in used:
                continue
            final.append(i)
            used.add(i)
    return final[:k]


def make_pool_cluster_selector(pool_emb, pool_masks, pool_cluster_labels, n_clusters, cfg):
    n_closest = int(cfg["n_closest"])
    min_support_slices = max(1, min(int(cfg.get("min_support_slices", 10)), n_closest))
    max_cd = cfg.get("max_cosine_distance")
    min_tr = cfg.get("min_tumor_ratio")
    min_px = int(cfg.get("min_tumor_pixels", 80))
    M = int(cfg["diversity_candidate_count"])

    def sims_fn(qemb):
        return (pool_emb @ qemb.astype(np.float32)).astype(np.float32)

    def select(query_slice, embed_fn, pool_slices, return_meta=False):
        q = embed_fn([query_slice])[0]
        sims = sims_fn(q)
        order = np.argsort(sims)[::-1]
        reps = []
        for c in range(n_clusters):
            members = np.where(pool_cluster_labels == c)[0]
            if members.size:
                reps.append(int(members[np.argmax(sims[members])]))
        reps = list(dict.fromkeys(reps)) or [int(order[0])]
        rep_arr = np.array(reps, dtype=int)
        if max_cd is None:
            eligible = rep_arr
        else:
            min_sim = 1.0 - float(max_cd)
            eligible = rep_arr[sims[rep_arr] >= min_sim]
        cand = pick_balanced(eligible, sims, pool_masks, M, min_tr, min_px)
        cand_set = set(cand)
        rep_order = rep_arr[np.argsort(sims[rep_arr])[::-1]].tolist()
        for ii in rep_order:
            if len(cand) >= M or ii in cand_set:
                break
            cand.append(ii)
            cand_set.add(ii)
        if not cand:
            cand = [int(order[0])]
        selected = cand[: min(n_closest, len(cand))]
        sel_set = set(selected)
        if len(selected) < min_support_slices:
            for ii in rep_order + order.tolist():
                ii = int(ii)
                if ii in sel_set:
                    continue
                selected.append(ii)
                sel_set.add(ii)
                if len(selected) >= min_support_slices:
                    break
        if len(selected) > n_closest:
            sa = np.array(selected, dtype=int)
            selected = sa[np.argsort(sims[sa])[::-1]][:n_closest].tolist()
        supp_i = [pool_slices[i] for i in selected]
        supp_m = [pool_masks[i] for i in selected]
        if return_meta:
            return {"selected": selected}, supp_i, supp_m
        return supp_i, supp_m

    return select


def make_embed_diverse_selector(pool_emb, pool_masks, cfg, enforce_part_ratio=True):
    n_closest = int(cfg["n_closest"])
    min_support_slices = max(1, min(int(cfg.get("min_support_slices", 10)), n_closest))
    max_cd = cfg.get("max_cosine_distance")
    min_tr = cfg.get("min_tumor_ratio")
    min_px = int(cfg.get("min_tumor_pixels", 80))
    M = int(cfg["diversity_candidate_count"])
    rs = int(cfg.get("kmeans_random_state", 42))
    ni = int(cfg.get("kmeans_n_init", 10))

    def select(query_slice, embed_fn, pool_slices, return_meta=False):
        q = embed_fn([query_slice])[0]
        sims = (pool_emb @ q.astype(np.float32)).astype(np.float32)
        order = np.argsort(sims)[::-1]
        if max_cd is None:
            eligible = order
        else:
            eligible = order[sims[order] >= (1.0 - float(max_cd))]
        cand = pick_balanced(eligible, sims, pool_masks, M, min_tr, min_px)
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
        if not cand:
            cand = [int(order[0])]
        X = pool_emb[np.array(cand, dtype=int)].astype(np.float64)
        Xs = StandardScaler().fit_transform(X)
        n_clust = min(n_closest, len(cand))
        labels = KMeans(n_clusters=n_clust, n_init=ni, random_state=rs).fit_predict(Xs)
        selected = []
        for c in range(n_clust):
            members = [cand[j] for j in np.where(labels == c)[0]]
            if members:
                selected.append(int(max(members, key=lambda i: float(sims[i]))))
        selected = list(dict.fromkeys(selected))
        sel_set = set(selected)
        if len(selected) < min_support_slices:
            for i in order:
                ii = int(i)
                if ii in sel_set:
                    continue
                selected.append(ii)
                sel_set.add(ii)
                if len(selected) >= min_support_slices:
                    break
        if len(selected) > n_closest:
            sa = np.array(selected, dtype=int)
            selected = sa[np.argsort(sims[sa])[::-1]][:n_closest].tolist()
        if enforce_part_ratio:
            selected = finalize_part_ratio(selected, sims, order, pool_masks, n_closest, min_tr, min_px)
        supp_i = [pool_slices[i] for i in selected]
        supp_m = [pool_masks[i] for i in selected]
        if return_meta:
            return {"selected": selected}, supp_i, supp_m
        return supp_i, supp_m

    return select


# ---------------------------------------------------------------------------
# Segmentation runners
# ---------------------------------------------------------------------------


def run_part_volume_segmentation(
    model,
    device,
    qid: str,
    slices_dir: Path,
    part: str,
    pool_slices,
    pool_masks,
    select_fn,
    embed_fn,
):
    """Per-part inference with masks_{part} as support/query GT."""
    mask_key = f"masks_{part}"
    qdata = load_case(qid, slices_dir)
    qslices = [qdata["images"][i] for i in range(len(qdata["images"]))]
    qmasks = [qdata[mask_key][i] for i in range(len(qdata[mask_key]))]
    z_indices = qdata["z_indices"]
    n = len(qslices)
    pred_128 = np.zeros((128, 128, n), dtype=np.float32)
    for i in range(n):
        supp_i, supp_m = select_fn(qslices[i], embed_fn, pool_slices)
        pred_128[:, :, i] = predict_slice(model, qslices[i], supp_i, supp_m, device)
    return {
        "pred_128": pred_128,
        "masks": qmasks,
        "has_gt": np.stack(qmasks).sum() > 0,
        "z_indices": z_indices,
        "case_id": qid,
    }


def run_volume_segmentation(model, device, qid, slices_dir, pool_slices, pool_masks, select_fn, embed_fn):
    qdata = load_case(qid, slices_dir)
    qslices = [qdata["images"][i] for i in range(len(qdata["images"]))]
    qmasks = [qdata["masks"][i] for i in range(len(qdata["masks"]))]
    z_indices = qdata["z_indices"]
    orig_shape = tuple(qdata["original_shape"])
    n = len(qslices)
    pred_128 = np.zeros((128, 128, n), dtype=np.float32)
    for i in range(n):
        supp_i, supp_m = select_fn(qslices[i], embed_fn, pool_slices)
        pred_128[:, :, i] = predict_slice(model, qslices[i], supp_i, supp_m, device)
    h, w, _d = orig_shape
    pred_vol = np.zeros(orig_shape, dtype=np.float32)
    for j in range(n):
        z = int(z_indices[j])
        pred_vol[:, :, z] = cv2.resize(pred_128[:, :, j], (w, h), interpolation=cv2.INTER_LINEAR)
    return {
        "pred_128": pred_128,
        "pred_vol": pred_vol,
        "masks": qmasks,
        "images": qslices,
        "has_gt": np.stack(qmasks).sum() > 0,
        "z_indices": z_indices,
        "original_shape": orig_shape,
    }


def fuse_modalities(pred_by_mod: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    mods = [m for m in pred_by_mod if weights.get(m, 0) > 0]
    if not mods:
        raise ValueError("No modalities with positive weight")
    out = np.zeros_like(pred_by_mod[mods[0]], dtype=np.float32)
    for m in mods:
        out += float(weights[m]) * pred_by_mod[m]
    return np.clip(out, 0.0, 1.0)


def align_modality_preds(
    preds: dict[str, dict],
    modalities: list[str],
    qid: str,
    ref_modality: str | None = None,
):
    """Align per-modality pred_128 stacks on common z_indices (intersection, or ref-modality grid)."""
    active = [m for m in modalities if m in preds and qid in preds[m]]
    if not active:
        raise ValueError(f"{qid}: no modality predictions to align")

    z_sets = [set(int(z) for z in preds[m][qid]["z_indices"]) for m in active]
    common = sorted(set.intersection(*z_sets)) if z_sets else []
    ref = ref_modality if ref_modality in active else active[0]
    if not common:
        common = sorted(int(z) for z in preds[ref][qid]["z_indices"])
    if not common:
        raise ValueError(f"{qid}: no slices available for multimodal fusion")

    aligned = {}
    for m in active:
        d = preds[m][qid]
        z_list = [int(z) for z in d["z_indices"]]
        z_to_j = {z: j for j, z in enumerate(z_list)}
        h, w = d["pred_128"].shape[:2]
        planes = [
            d["pred_128"][:, :, z_to_j[z]] if z in z_to_j else np.zeros((h, w), dtype=np.float32)
            for z in common
        ]
        aligned[m] = np.stack(planes, axis=-1)

    ref_d = preds[ref][qid]
    ref_z_to_j = {int(z): j for j, z in enumerate(ref_d["z_indices"])}
    masks_al = [
        ref_d["masks"][ref_z_to_j[z]] if z in ref_z_to_j else np.zeros((128, 128), dtype=np.float32)
        for z in common
    ]
    return common, aligned, masks_al


def fuse_modality_predictions(
    preds: dict[str, dict],
    modalities: list[str],
    weights: dict[str, float],
    qid: str,
    ref_modality: str | None = None,
) -> dict:
    """
    Fuse per-modality slice predictions for one case.

    Uses z-index intersection when possible; otherwise anchors on the reference modality
    (highest fusion weight by default) and renormalises weights per slice when a modality
    is missing that z (common for medullo when modalities pass different slice filters).
    """
    active = [
        m
        for m in modalities
        if float(weights.get(m, 0)) > 0 and m in preds and qid in preds[m]
    ]
    if not active:
        raise ValueError(f"{qid}: no active modalities for fusion")

    z_sets = [set(int(z) for z in preds[m][qid]["z_indices"]) for m in active]
    common = sorted(set.intersection(*z_sets)) if z_sets else []
    if ref_modality and ref_modality in active:
        ref = ref_modality
    else:
        ref = max(active, key=lambda m: float(weights.get(m, 0)))
    if not common:
        common = sorted(int(z) for z in preds[ref][qid]["z_indices"])
    if not common:
        raise ValueError(f"{qid}: no slices available for multimodal fusion")

    ref_d = preds[ref][qid]
    ref_z_to_j = {int(z): j for j, z in enumerate(ref_d["z_indices"])}
    h, w = ref_d["pred_128"].shape[:2]
    n = len(common)
    fused = np.zeros((h, w, n), dtype=np.float32)
    masks_al = []

    for out_i, z in enumerate(common):
        w_sum = 0.0
        for m in active:
            w = float(weights.get(m, 0))
            if w <= 0:
                continue
            d = preds[m][qid]
            z_to_j = {int(zz): j for j, zz in enumerate(d["z_indices"])}
            if z not in z_to_j:
                continue
            fused[:, :, out_i] += w * d["pred_128"][:, :, z_to_j[z]]
            w_sum += w
        if w_sum > 0:
            fused[:, :, out_i] /= w_sum
        masks_al.append(
            ref_d["masks"][ref_z_to_j[z]] if z in ref_z_to_j else np.zeros((h, w), dtype=np.float32)
        )

    return {
        "pred_128": np.clip(fused, 0.0, 1.0),
        "masks": masks_al,
        "z_indices": common,
        "has_gt": np.stack(masks_al).sum() > 0 if masks_al else False,
        "case_id": qid,
    }


def dice_for_result(result: dict, threshold: float = 0.5) -> float | None:
    return compute_dice({result.get("case_id", "x"): result}, threshold=threshold).get(
        result.get("case_id", "x")
    )


# ---------------------------------------------------------------------------
# Checkpoints (resumable script)
# ---------------------------------------------------------------------------


def _masks_to_stack(masks) -> np.ndarray:
    if isinstance(masks, np.ndarray) and masks.ndim == 3:
        return masks.astype(np.float32)
    return np.stack([np.asarray(m, dtype=np.float32) for m in masks], axis=0)


def save_pred_checkpoint(path: Path, result: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        pred_128=np.asarray(result["pred_128"], dtype=np.float32),
        masks=_masks_to_stack(result["masks"]),
        z_indices=np.asarray(result["z_indices"], dtype=np.int32),
        has_gt=np.bool_(result.get("has_gt", True)),
    )


def load_pred_checkpoint(path: Path, case_id: str | None = None) -> dict:
    d = np.load(path, allow_pickle=False)
    n = int(d["masks"].shape[0])
    masks = [d["masks"][i] for i in range(n)]
    cid = case_id or path.stem
    return {
        "pred_128": d["pred_128"],
        "masks": masks,
        "z_indices": d["z_indices"],
        "has_gt": bool(d["has_gt"]),
        "case_id": cid,
    }


def write_json_atomic(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tmp.replace(path)


def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def checkpoint_case_path(root: Path, stage: str, case_id: str, part: str | None = None, mod: str | None = None) -> Path:
    root = Path(root)
    safe = case_id.replace("/", "_")
    if stage == "wt":
        return root / "wt" / f"{safe}.npz"
    if stage == "parts":
        return root / "parts" / f"p{part}" / mod / f"{safe}.npz"
    if stage == "fused":
        return root / "fused" / f"p{part}" / f"{safe}.npz"
    raise ValueError(f"Unknown checkpoint stage: {stage}")


def list_completed_cases(root: Path, stage: str, part: str | None = None, mod: str | None = None) -> set[str]:
    if stage == "wt":
        d = Path(root) / "wt"
    elif stage == "parts":
        d = Path(root) / "parts" / f"p{part}" / mod
    elif stage == "fused":
        d = Path(root) / "fused" / f"p{part}"
    else:
        raise ValueError(stage)
    if not d.is_dir():
        return set()
    return {p.stem for p in d.glob("*.npz")}


def setup_wt_pool_selector(
    support_ids: list[str],
    slices_dir: Path,
    config: dict,
    embed_fn,
    cache_path: Path | None = None,
):
    """Build MedSigLIP pool embeddings + pool-cluster selector for whole tumour."""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    pool_slices, pool_masks = get_all_support_slices(support_ids, slices_dir)
    cache_path = Path(cache_path) if cache_path else None
    if cache_path is not None and cache_path.is_file():
        cached = np.load(cache_path, allow_pickle=False)
        pool_emb = cached["pool_emb"].astype(np.float32)
        pool_labels = cached["pool_labels"]
        n_clust = int(cached["n_clusters"])
        return pool_slices, pool_masks, make_pool_cluster_selector(
            pool_emb, pool_masks, pool_labels, n_clust, config
        )

    pool_emb = embed_fn(pool_slices)
    Xs = StandardScaler().fit_transform(pool_emb.astype(np.float64))
    n_clust = min(int(config["diversity_candidate_count"]), len(pool_slices))
    pool_labels = KMeans(
        n_clusters=n_clust,
        n_init=int(config["kmeans_n_init"]),
        random_state=int(config["kmeans_random_state"]),
    ).fit_predict(Xs)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            pool_emb=pool_emb.astype(np.float32),
            pool_labels=pool_labels.astype(np.int32),
            n_clusters=np.int32(n_clust),
        )
    selector = make_pool_cluster_selector(pool_emb, pool_masks, pool_labels, n_clust, config)
    return pool_slices, pool_masks, selector


def fuse_case_from_checkpoints(
    ckpt_root: Path,
    part: str,
    qid: str,
    modalities: list[str],
    weights: dict[str, float],
) -> dict:
    preds: dict[str, dict] = {m: {} for m in modalities}
    for m in modalities:
        p = checkpoint_case_path(ckpt_root, "parts", qid, part=part, mod=m)
        preds[m][qid] = load_pred_checkpoint(p, qid)
    return fuse_modality_predictions(preds, modalities, weights, qid)


def update_dice_json(dice_path: Path, case_id: str, score: float | None, flush_every: int = 1) -> dict:
    dice_path = Path(dice_path)
    table = read_json(dice_path) if dice_path.is_file() else {}
    table[case_id] = score
    if flush_every <= 1 or len(table) % flush_every == 0:
        write_json_atomic(dice_path, table)
    return table


def flush_dice_json(dice_path: Path, table: dict) -> None:
    write_json_atomic(dice_path, table)
