"""
UniverSeg prediction utilities for notebooks and experiments.
"""

from __future__ import annotations

import numpy as np
import cv2
import torch
from pathlib import Path
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
SLICES_DIR = _REPO_ROOT / "data" / "slices"


def repo_root() -> Path:
    """Repository root (directory with setup.py), whether cwd is repo root or notebooks/."""
    cwd = Path.cwd().resolve()
    if (cwd / "setup.py").exists() and (cwd / "universeg").is_dir():
        return cwd
    parent = cwd.parent
    if (parent / "setup.py").exists() and (parent / "universeg").is_dir():
        return parent
    return cwd


def resolve_config_paths(config: dict, root: Optional[Path] = None) -> None:
    """Resolve relative path fields in config against repo root (mutates config)."""
    root = root or repo_root()
    path_keys = (
        "slices_dir",
        "slices_base",
        "support_slices_base",
        "validation_slices_base",
        "checkpoint",
        "output_dir",
        "test_data_dir",
        "support_data_dir",
        "raw_data_dir",
        "slices_root",
        "submission_dir",
        "predictions_dir",
        "fusion_output_dir",
        "checkpoint_dir",
        "eval_run_dir",
        "query_data_dir",
        "medullo_slices_base",
    )
    for k in path_keys:
        if k not in config or config[k] is None:
            continue
        val = config[k]
        if not isinstance(val, str) or not val.strip():
            continue
        if not Path(val).is_absolute():
            config[k] = str((root / val).resolve())


def load_model(checkpoint_path: Optional[str] = None):
    """Load UniverSeg model. Returns (model, device)."""
    from universeg.model import UniverSeg

    if checkpoint_path is None:
        checkpoint_path = str(_REPO_ROOT / "checkpoints" / "universeg_v1_nf64_ss64_STA.pt")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UniverSeg(encoder_blocks=[64, 64, 64, 64])
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, device


def load_case(case_id: str, slices_dir: Path = None) -> dict:
    """Load pre-generated slices. Returns dict with images, masks, original_shape, z_indices."""
    base = slices_dir or SLICES_DIR
    data = np.load(base / f"{case_id}.npz", allow_pickle=True)
    return dict(data)


def get_available_cases(slices_dir: Path = None) -> list:
    """List available case IDs from slices directory."""
    base = slices_dir or SLICES_DIR
    return sorted([p.stem for p in base.glob("*.npz")])


def _indices_with_tumor_priority(
    n_total: int,
    masks_list: list,
    n_use: int,
    min_tumor_ratio: float,
    min_tumor_pixels: int = 50,
) -> np.ndarray:
    """Select n_use indices so that at least min_tumor_ratio fraction are tumor slices (mask.sum() > min_tumor_pixels)."""
    tumor_idx = [i for i in range(n_total) if np.asarray(masks_list[i]).sum() > min_tumor_pixels]
    non_tumor_idx = [i for i in range(n_total) if i not in tumor_idx]
    n_tumor_want = max(0, int(round(n_use * min_tumor_ratio)))
    n_other_want = n_use - n_tumor_want
    n_tumor_actual = min(n_tumor_want, len(tumor_idx))
    n_other_actual = min(n_other_want, len(non_tumor_idx), n_use - n_tumor_actual)
    if n_tumor_actual < n_tumor_want and len(non_tumor_idx) > n_other_actual:
        n_other_actual = min(n_use - n_tumor_actual, len(non_tumor_idx))
    indices = []
    if tumor_idx and n_tumor_actual > 0:
        tt = np.linspace(0, len(tumor_idx) - 1, n_tumor_actual, dtype=int)
        indices.extend([tumor_idx[i] for i in tt])
    if non_tumor_idx and n_other_actual > 0:
        nn = np.linspace(0, len(non_tumor_idx) - 1, n_other_actual, dtype=int)
        indices.extend([non_tumor_idx[i] for i in nn])
    indices = sorted(indices)[:n_use]
    return np.array(indices, dtype=int)


def build_support_set_whole_patient(
    support_spec,
    slices_dir: Path = None,
    max_slices: int = None,
    slice_step: int = 1,
    min_tumor_ratio: float = None,
    min_tumor_pixels: int = 50,
) -> tuple[list, list]:
    """
    Build support set from one or more patients.

    support_spec: either
      - str: one patient ID → use all its slices (with optional slice_step / max_slices).
      - list of dicts: [{"id": "case_id", "ratio": 0.5}, ...] → for each patient use
        a fraction of slices (ratio in (0, 1]). Missing ratio defaults to 1.0.
    min_tumor_ratio: if set (e.g. 0.7), at least this fraction of selected slices will be
      tumor slices (mask sum > min_tumor_pixels). Ensures support has more tumor than non-tumor.
    min_tumor_pixels: threshold for considering a slice as containing tumor.
    Returns (support_slices, support_masks).
    """
    base = slices_dir or SLICES_DIR
    support_slices, support_masks = [], []

    if isinstance(support_spec, str):
        data = load_case(support_spec, base)
        n_total = len(data["images"])
        step_indices = list(range(0, n_total, slice_step))
        images = [data["images"][i] for i in step_indices]
        masks = [data["masks"][i] for i in step_indices]
        n_step = len(images)
        if max_slices is not None and n_step > max_slices:
            if min_tumor_ratio is not None:
                indices = _indices_with_tumor_priority(
                    n_step, masks, max_slices, min_tumor_ratio, min_tumor_pixels
                )
                images = [images[i] for i in indices]
                masks = [masks[i] for i in indices]
            else:
                idx = np.linspace(0, n_step - 1, max_slices, dtype=int)
                images = [images[i] for i in idx]
                masks = [masks[i] for i in idx]
        support_slices.extend(images)
        support_masks.extend(masks)
        return support_slices, support_masks

    for item in support_spec:
        if isinstance(item, dict):
            case_id = item["id"]
            ratio = item.get("ratio", 1.0)
        else:
            case_id, ratio = item[0], item[1] if len(item) > 1 else 1.0
        data = load_case(case_id, base)
        n_total = len(data["images"])
        n_use = max(1, int(round(n_total * ratio)))
        if min_tumor_ratio is not None:
            masks_list = [data["masks"][i] for i in range(n_total)]
            indices = _indices_with_tumor_priority(
                n_total, masks_list, n_use, min_tumor_ratio, min_tumor_pixels
            )
        else:
            indices = np.linspace(0, n_total - 1, n_use, dtype=int)
        for i in indices:
            support_slices.append(data["images"][i])
            support_masks.append(data["masks"][i])

    if max_slices is not None and len(support_slices) > max_slices:
        idx = np.linspace(0, len(support_slices) - 1, max_slices, dtype=int)
        support_slices = [support_slices[i] for i in idx]
        support_masks = [support_masks[i] for i in idx]
    return support_slices, support_masks


def build_support_set_whole_patient_for_part(
    support_spec,
    part: str,
    slices_dir: Path = None,
    max_slices: int = None,
    slice_step: int = 1,
) -> tuple[list, list]:
    """
    Same as build_support_set_whole_patient but uses per-part masks.
    part: "1" (necrosis), "2" (edema), or "4" (enhancing tumor).
    Requires npz files to contain masks_1, masks_2, masks_4 (run brats-slice-pipeline first).
    Returns (support_slices, support_masks).
    """
    if part not in ("1", "2", "4"):
        raise ValueError('part must be "1", "2", or "4" (BraTS labels)')
    mask_key = f"masks_{part}"
    base = slices_dir or SLICES_DIR
    support_slices, support_masks = [], []

    if isinstance(support_spec, str):
        data = load_case(support_spec, base)
        if mask_key not in data:
            raise KeyError(
                f'Case {support_spec} has no "{mask_key}". '
                "Re-run brats-slice-pipeline.ipynb to generate per-part masks."
            )
        part_masks = data[mask_key]
        images = [data["images"][i] for i in range(0, len(data["images"]), slice_step)]
        masks = [part_masks[i] for i in range(0, len(part_masks), slice_step)]
        if max_slices is not None and len(images) > max_slices:
            idx = np.linspace(0, len(images) - 1, max_slices, dtype=int)
            images = [images[i] for i in idx]
            masks = [masks[i] for i in idx]
        support_slices.extend(images)
        support_masks.extend(masks)
        return support_slices, support_masks

    for item in support_spec:
        if isinstance(item, dict):
            case_id = item["id"]
            ratio = item.get("ratio", 1.0)
        else:
            case_id, ratio = item[0], item[1] if len(item) > 1 else 1.0
        data = load_case(case_id, base)
        if mask_key not in data:
            raise KeyError(
                f'Case {case_id} has no "{mask_key}". '
                "Re-run brats-slice-pipeline.ipynb to generate per-part masks."
            )
        part_masks = data[mask_key]
        n_total = len(data["images"])
        n_use = max(1, int(round(n_total * ratio)))
        indices = np.linspace(0, n_total - 1, n_use, dtype=int)
        for i in indices:
            support_slices.append(data["images"][i])
            support_masks.append(part_masks[i])

    if max_slices is not None and len(support_slices) > max_slices:
        idx = np.linspace(0, len(support_slices) - 1, max_slices, dtype=int)
        support_slices = [support_slices[i] for i in idx]
        support_masks = [support_masks[i] for i in idx]
    return support_slices, support_masks


def get_all_support_slices(
    support_case_ids: list,
    slices_dir: Path = None,
) -> tuple[list, list]:
    """
    Build a pool of all (image, mask) slices from the given support cases.
    Returns (support_slices, support_masks) — flat lists from all cases.
    """
    base = slices_dir or SLICES_DIR
    support_slices, support_masks = [], []
    for case_id in support_case_ids:
        data = load_case(case_id, base)
        n = len(data["images"])
        for i in range(n):
            support_slices.append(data["images"][i])
            support_masks.append(data["masks"][i])
    return support_slices, support_masks


def get_all_support_slices_for_part(
    support_case_ids: list,
    slices_dir: Path,
    part: str,
) -> tuple[list, list]:
    """
    Flat pool of (image, mask) slices from support cases using per-part BraTS masks.
    part: "1" (necrosis), "2" (edema), or "4" (enhancing). Uses masks_{part} in each npz.
    """
    if part not in ("1", "2", "4"):
        raise ValueError('part must be "1", "2", or "4" (BraTS labels)')
    mask_key = f"masks_{part}"
    support_slices, support_masks = [], []
    for case_id in support_case_ids:
        data = load_case(case_id, slices_dir)
        if mask_key not in data:
            raise KeyError(
                f'Case {case_id} has no "{mask_key}". '
                "Re-run brats-slice-pipeline (multimodal) to generate per-part masks."
            )
        n = len(data["images"])
        for i in range(n):
            support_slices.append(data["images"][i])
            support_masks.append(data[mask_key][i])
    return support_slices, support_masks


def compute_slice_region_ratios(
    mask_necrosis: np.ndarray,
    mask_edema: np.ndarray,
    mask_et: np.ndarray,
) -> np.ndarray:
    """
    BraTS per-slice ratios over full H*W: [edema_ratio, et_ratio, necrosis_ratio].
    Uses masks_2 (edema), masks_4 (enhancing / ET), masks_1 (necrosis).
    """
    m1 = np.asarray(mask_necrosis, dtype=np.float64)
    m2 = np.asarray(mask_edema, dtype=np.float64)
    m4 = np.asarray(mask_et, dtype=np.float64)
    total = float(m1.size)
    if total < 1.0:
        total = 1.0
    nec = float(m1.sum())
    ede = float(m2.sum())
    et = float(m4.sum())
    return np.array([ede / total, et / total, nec / total], dtype=np.float32)


def get_all_support_slices_with_region_stats(
    support_case_ids: list,
    slices_dir: Path,
    part: str,
) -> tuple[list, list, np.ndarray]:
    """
    Like get_all_support_slices_for_part but also returns (N, 3) region ratios per slice
    [edema, et, necrosis]. Requires masks_1, masks_2, masks_4 in each npz.
    """
    if part not in ("1", "2", "4"):
        raise ValueError('part must be "1", "2", or "4" (BraTS labels)')
    mask_key = f"masks_{part}"
    support_slices, support_masks = [], []
    region_rows: list[np.ndarray] = []
    for case_id in support_case_ids:
        data = load_case(case_id, slices_dir)
        for k in (mask_key, "masks_1", "masks_2", "masks_4"):
            if k not in data:
                raise KeyError(
                    f'Case {case_id} has no "{k}". '
                    "Re-run brats-slice-pipeline (multimodal) for per-part masks."
                )
        n = len(data["images"])
        for i in range(n):
            support_slices.append(data["images"][i])
            support_masks.append(data[mask_key][i])
            region_rows.append(
                compute_slice_region_ratios(
                    data["masks_1"][i],
                    data["masks_2"][i],
                    data["masks_4"][i],
                )
            )
    return support_slices, support_masks, np.stack(region_rows, axis=0)


def _cosine_similarity_slice(query: np.ndarray, support_list: list) -> np.ndarray:
    """Compute cosine similarity between query (H,W) and each support image. Returns 1D array of length len(support_list)."""
    q = query.astype(np.float32).ravel()
    q_norm = np.linalg.norm(q)
    if q_norm < 1e-12:
        return np.zeros(len(support_list), dtype=np.float32)
    q = q / q_norm
    sims = np.zeros(len(support_list), dtype=np.float32)
    for j, s in enumerate(support_list):
        s_flat = np.asarray(s, dtype=np.float32).ravel()
        sn = np.linalg.norm(s_flat)
        if sn < 1e-12:
            sims[j] = 0.0
        else:
            sims[j] = float(np.dot(q, s_flat / sn))
    return sims


def select_k_closest_by_cosine(
    query_slice: np.ndarray,
    support_slices: list,
    support_masks: list,
    k: int = 10,
    min_tumor_ratio: float = None,
    min_tumor_pixels: int = 50,
) -> tuple[list, list]:
    """
    Select the k support slices closest to query_slice by cosine similarity (on flattened images).
    If min_tumor_ratio is set (e.g. 0.7), at least that fraction of the k will be tumor slices
    (mask.sum() > min_tumor_pixels), so the model gets enough positive examples and Dice is not
    driven to zero by support sets full of empty masks.
    Returns (list of k images, list of k masks).
    """
    n = len(support_slices)
    sims = _cosine_similarity_slice(query_slice, support_slices)
    if min_tumor_ratio is None or min_tumor_ratio <= 0:
        idx = np.argsort(sims)[::-1][:k]
        return (
            [support_slices[i] for i in idx],
            [support_masks[i] for i in idx],
        )
    tumor_idx = [i for i in range(n) if np.asarray(support_masks[i]).sum() > min_tumor_pixels]
    non_tumor_idx = [i for i in range(n) if i not in tumor_idx]
    n_tumor_want = max(0, int(round(k * min_tumor_ratio)))
    n_other_want = k - n_tumor_want
    selected = []
    if tumor_idx and n_tumor_want > 0:
        sims_tumor = np.array([sims[i] for i in tumor_idx])
        order_tumor = np.argsort(sims_tumor)[::-1][:n_tumor_want]
        selected.extend([tumor_idx[j] for j in order_tumor])
    if non_tumor_idx and n_other_want > 0:
        sims_non = np.array([sims[i] for i in non_tumor_idx])
        order_non = np.argsort(sims_non)[::-1][:n_other_want]
        selected.extend([non_tumor_idx[j] for j in order_non])
    selected = selected[:k]
    return (
        [support_slices[i] for i in selected],
        [support_masks[i] for i in selected],
    )


def build_support_set(
    support_case_ids: list,
    n_cases: int,
    slices_per_case: int = 5,
    slices_dir: Path = None,
    support_slice_ratios: list = None,
) -> tuple[list, list]:
    """
    Build support set from first n_cases.

    - If support_slice_ratios is set (e.g. [0.25, 0.5, 0.75]): for each case, pick slices at
      those positions along the volume (ratio 0 = first slice, 1 = last). For each chosen
      slice we also include the slice before and after (so 3 slices per ratio, fewer at
      boundaries). Works regardless of how many slices each case has.
    - Else: use slices_per_case slices per case (tumor-based, spread across volume).
    Returns (support_slices, support_masks).
    """
    support_slices, support_masks = [], []
    cases_to_use = support_case_ids[:n_cases]

    if support_slice_ratios is not None:
        for case_id in cases_to_use:
            data = load_case(case_id, slices_dir)
            images, masks = data["images"], data["masks"]
            n = len(images)
            if n == 0:
                continue
            indices_set = set()
            for r in support_slice_ratios:
                idx = int(round(r * (n - 1)))  # 0 -> 0, 1 -> n-1
                for off in (-1, 0, 1):
                    i = max(0, min(n - 1, idx + off))
                    indices_set.add(i)
            for i in sorted(indices_set):
                support_slices.append(images[i])
                support_masks.append(masks[i])
        return support_slices, support_masks

    # Legacy: slices_per_case with tumor-based selection
    for case_id in cases_to_use:
        data = load_case(case_id, slices_dir)
        masks = data["masks"]
        tumor_idx = [i for i in range(len(masks)) if masks[i].sum() > 50]
        if not tumor_idx:
            tumor_idx = list(range(len(masks)))
        n = min(slices_per_case, len(tumor_idx))
        idx = [tumor_idx[i] for i in np.linspace(0, len(tumor_idx) - 1, n, dtype=int)]
        support_slices.extend([data["images"][i] for i in idx])
        support_masks.extend([data["masks"][i] for i in idx])
    return support_slices, support_masks


def _to_tensor(x, device):
    if isinstance(x, torch.Tensor):
        x = x.detach().float()
        return x.unsqueeze(0).unsqueeze(0).to(device) if x.dim() == 2 else x.to(device)
    return torch.from_numpy(x).float().unsqueeze(0).unsqueeze(0).to(device)


@torch.no_grad()
def predict_slice(model, query_slice, support_slices, support_masks, device):
    """Segment one slice. Returns (128, 128) prediction."""
    query = _to_tensor(query_slice, device)
    supp_imgs = torch.stack(
        [_to_tensor(s, device).squeeze(0) for s in support_slices], dim=0
    ).unsqueeze(0)
    supp_masks = torch.stack(
        [_to_tensor(m, device).squeeze(0) for m in support_masks], dim=0
    ).unsqueeze(0)
    pred = model(query, supp_imgs, supp_masks)
    pred = torch.sigmoid(pred)
    return pred.squeeze().cpu().numpy()


def _run_single_config(
    model, device, support_case_ids, query_case_ids, n_cases, slices_per_case, base, verbose,
    support_slice_ratios=None,
):
    """Run segmentation for one n_support_cases config. Returns {query_id: data}."""
    support_slices, support_masks = build_support_set(
        support_case_ids, n_cases, slices_per_case, base, support_slice_ratios
    )
    if verbose:
        print(f"  {n_cases} support → {len(support_slices)} slices", end=" ... ")
    results = {}
    for qid in query_case_ids:
        qdata = load_case(qid, base)
        qslices = [qdata["images"][i] for i in range(len(qdata["images"]))]
        qmasks = [qdata["masks"][i] for i in range(len(qdata["masks"]))]
        z_indices = qdata["z_indices"]
        orig_shape = tuple(qdata["original_shape"])
        pred_128 = np.zeros((128, 128, len(qslices)), dtype=np.float32)
        for i in range(len(qslices)):
            pred_128[:, :, i] = predict_slice(
                model, qslices[i], support_slices, support_masks, device
            )
        h, w, d = orig_shape
        pred_vol = np.zeros(orig_shape, dtype=np.float32)
        for i in range(len(qslices)):
            z = int(z_indices[i])
            pred_vol[:, :, z] = cv2.resize(
                pred_128[:, :, i], (w, h), interpolation=cv2.INTER_LINEAR
            )
        has_gt = np.stack(qmasks).sum() > 0
        results[qid] = {
            "pred_128": pred_128,
            "pred_vol": pred_vol,
            "masks": qmasks,
            "images": qslices,
            "original_shape": orig_shape,
            "has_gt": has_gt,
        }
    if verbose:
        print("done")
    return results


def run_segmentation_cosine_support(
    model,
    device,
    support_case_ids: list,
    query_case_ids: list,
    n_closest: int = 10,
    n_previous: int = 2,
    slices_dir: Path = None,
    min_tumor_ratio: float = None,
    min_tumor_pixels: int = 50,
    verbose: bool = True,
) -> dict:
    """
    Segment query cases using a per-slice support set:
    1) For each query slice, select the n_closest support slices by cosine similarity (flattened image).
       If min_tumor_ratio is set (e.g. 0.7), at least that fraction of the k are tumor slices,
       so the support set is not dominated by empty masks (which causes near-zero Dice).
    2) For slice index >= 1, add the 1 previous (image, prediction) to the support set.
    3) For slice index >= 2, add the 2 previous (image, prediction) to the support set.
    So: slice 0 → 10 support; slice 1 → 10 + 1 = 11; slice 2+ → 10 + 2 = 12.
    Returns: {query_id: {pred_128, pred_vol, masks, images, original_shape, has_gt}}
    """
    base = Path(slices_dir) if slices_dir else SLICES_DIR
    pool_slices, pool_masks = get_all_support_slices(support_case_ids, base)
    if verbose:
        print(f"Support pool: {len(pool_slices)} slices from {len(support_case_ids)} cases")
    results = {}
    for qid in query_case_ids:
        if verbose:
            print(f"  {qid}...", end=" ", flush=True)
        qdata = load_case(qid, base)
        qslices = [qdata["images"][i] for i in range(len(qdata["images"]))]
        qmasks = [qdata["masks"][i] for i in range(len(qdata["masks"]))]
        z_indices = qdata["z_indices"]
        orig_shape = tuple(qdata["original_shape"])
        n_slices = len(qslices)
        pred_128 = np.zeros((128, 128, n_slices), dtype=np.float32)
        for i in range(n_slices):
            supp_imgs, supp_masks = select_k_closest_by_cosine(
                qslices[i], pool_slices, pool_masks, k=n_closest,
                min_tumor_ratio=min_tumor_ratio,
                min_tumor_pixels=min_tumor_pixels,
            )
            if n_previous >= 1 and i >= 1:
                supp_imgs = supp_imgs + [qslices[i - 1]]
                prev_mask = pred_128[:, :, i - 1]
                supp_masks = supp_masks + [prev_mask]
            if n_previous >= 2 and i >= 2:
                supp_imgs = supp_imgs + [qslices[i - 2]]
                supp_masks = supp_masks + [pred_128[:, :, i - 2]]
            pred_128[:, :, i] = predict_slice(
                model, qslices[i], supp_imgs, supp_masks, device
            )
        h, w, d = orig_shape
        pred_vol = np.zeros(orig_shape, dtype=np.float32)
        for i in range(n_slices):
            z = int(z_indices[i])
            pred_vol[:, :, z] = cv2.resize(
                pred_128[:, :, i], (w, h), interpolation=cv2.INTER_LINEAR
            )
        has_gt = np.stack(qmasks).sum() > 0
        results[qid] = {
            "pred_128": pred_128,
            "pred_vol": pred_vol,
            "masks": qmasks,
            "images": qslices,
            "original_shape": orig_shape,
            "has_gt": has_gt,
        }
        if verbose:
            print("done")
    return results


def run_segmentation(
    model,
    device,
    support_case_ids: list,
    query_case_ids: list,
    n_support_cases,  # int or list[int] to compare
    slices_per_case: int = 5,
    slices_dir: Path = None,
    support_slice_ratios: list = None,
    verbose: bool = True,
) -> dict:
    """
    Run segmentation. If n_support_cases is a list, runs for each and compares.
    Returns (single): {query_id: {pred_128, pred_vol, masks, images, original_shape}}
    Returns (multi):  {query_id: {n_support: {pred_128, pred_vol, masks, images, original_shape}}}
    """
    n_list = [n_support_cases] if isinstance(n_support_cases, int) else n_support_cases
    base = Path(slices_dir) if slices_dir else SLICES_DIR

    if len(n_list) == 1:
        return _run_single_config(
            model, device, support_case_ids, query_case_ids,
            n_list[0], slices_per_case, base, verbose, support_slice_ratios
        )

    # Multiple configs
    results = {qid: {} for qid in query_case_ids}
    for n_cases in n_list:
        if n_cases > len(support_case_ids):
            if verbose:
                print(f"  Skip {n_cases} support (only {len(support_case_ids)} in list)")
            continue
        single = _run_single_config(
            model, device, support_case_ids, query_case_ids,
            n_cases, slices_per_case, base, verbose, support_slice_ratios
        )
        for qid, data in single.items():
            results[qid][n_cases] = data
    return results


def run_segmentation_whole_patient(
    model,
    device,
    support_case_id: str = None,
    support_patients: list = None,
    query_case_ids: list = None,
    slices_dir: Path = None,
    max_support_slices: int = None,
    slice_step: int = 1,
    min_tumor_ratio: float = None,
    min_tumor_pixels: int = 50,
    verbose: bool = True,
) -> dict:
    """
    Support = slices from one or more patients (see support_spec in build_support_set_whole_patient).
    Pass either support_case_id (str, one patient, all slices) or support_patients (list of
    {id, ratio} for multiple patients with distributed slice selection).
    min_tumor_ratio: if set (e.g. 0.7), at least this fraction of support slices are tumor slices.
    Returns: {query_id: {pred_128, pred_vol, masks, images, original_shape, has_gt}}
    """
    base = Path(slices_dir) if slices_dir else SLICES_DIR
    if support_patients is not None:
        support_spec = support_patients
    elif support_case_id is not None:
        support_spec = support_case_id
    else:
        raise ValueError("Provide either support_case_id or support_patients")
    support_slices, support_masks = build_support_set_whole_patient(
        support_spec, base, max_support_slices, slice_step,
        min_tumor_ratio=min_tumor_ratio,
        min_tumor_pixels=min_tumor_pixels,
    )
    if verbose:
        if isinstance(support_spec, str):
            print(f"Support: {support_spec} → {len(support_slices)} slices")
        else:
            parts = [f"{p['id']}({p.get('ratio', 1)})" for p in support_spec]
            print(f"Support: {', '.join(parts)} → {len(support_slices)} slices")
    results = {}
    for qid in query_case_ids:
        if verbose:
            print(f"  Segmenting {qid}...", end=" ")
        qdata = load_case(qid, base)
        qslices = [qdata["images"][i] for i in range(len(qdata["images"]))]
        qmasks = [qdata["masks"][i] for i in range(len(qdata["masks"]))]
        z_indices = qdata["z_indices"]  # which z in original volume each slice corresponds to (may be fewer than d if black slices excluded)
        orig_shape = tuple(qdata["original_shape"])
        pred_128 = np.zeros((128, 128, len(qslices)), dtype=np.float32)
        for i in range(len(qslices)):
            pred_128[:, :, i] = predict_slice(
                model, qslices[i], support_slices, support_masks, device
            )
        h, w, d = orig_shape
        pred_vol = np.zeros(orig_shape, dtype=np.float32)
        for i in range(len(qslices)):
            z = int(z_indices[i])
            pred_vol[:, :, z] = cv2.resize(
                pred_128[:, :, i], (w, h), interpolation=cv2.INTER_LINEAR
            )
        has_gt = np.stack(qmasks).sum() > 0
        results[qid] = {
            "pred_128": pred_128,
            "pred_vol": pred_vol,
            "masks": qmasks,
            "images": qslices,
            "original_shape": orig_shape,
            "has_gt": has_gt,
        }
        if verbose:
            print("done")
    return results


def run_segmentation_whole_patient_per_part(
    model,
    device,
    part: str,
    support_case_id: str = None,
    support_patients: list = None,
    query_case_ids: list = None,
    slices_dir: Path = None,
    max_support_slices: int = None,
    slice_step: int = 1,
    verbose: bool = True,
) -> dict:
    """
    Same as run_segmentation_whole_patient but for one BraTS part only.
    part: "1" (necrosis), "2" (edema), or "4" (enhancing tumor).
    Support and query masks use masks_1, masks_2, or masks_4 from the npz files.
    Returns: {query_id: {pred_128, pred_vol, masks, images, original_shape, has_gt}}
    """
    if part not in ("1", "2", "4"):
        raise ValueError('part must be "1", "2", or "4"')
    mask_key = f"masks_{part}"
    base = Path(slices_dir) if slices_dir else SLICES_DIR
    if support_patients is not None:
        support_spec = support_patients
    elif support_case_id is not None:
        support_spec = support_case_id
    else:
        raise ValueError("Provide either support_case_id or support_patients")
    support_slices, support_masks = build_support_set_whole_patient_for_part(
        support_spec, part, base, max_support_slices, slice_step
    )
    if verbose:
        part_name = {"1": "necrosis", "2": "edema", "4": "enhancing"}[part]
        if isinstance(support_spec, str):
            print(f"Part {part} ({part_name}): Support {support_spec} → {len(support_slices)} slices")
        else:
            parts_str = [f"{p['id']}({p.get('ratio', 1)})" for p in support_spec]
            print(f"Part {part} ({part_name}): Support {', '.join(parts_str)} → {len(support_slices)} slices")
    results = {}
    for qid in query_case_ids:
        if verbose:
            print(f"  Segmenting {qid} (part {part})...", end=" ")
        qdata = load_case(qid, base)
        if mask_key not in qdata:
            raise KeyError(
                f'Case {qid} has no "{mask_key}". Re-run brats-slice-pipeline.ipynb.'
            )
        qslices = [qdata["images"][i] for i in range(len(qdata["images"]))]
        qmasks = [qdata[mask_key][i] for i in range(len(qdata[mask_key]))]
        z_indices = qdata["z_indices"]
        orig_shape = tuple(qdata["original_shape"])
        pred_128 = np.zeros((128, 128, len(qslices)), dtype=np.float32)
        for i in range(len(qslices)):
            pred_128[:, :, i] = predict_slice(
                model, qslices[i], support_slices, support_masks, device
            )
        h, w, d = orig_shape
        pred_vol = np.zeros(orig_shape, dtype=np.float32)
        for i in range(len(qslices)):
            z = int(z_indices[i])
            pred_vol[:, :, z] = cv2.resize(
                pred_128[:, :, i], (w, h), interpolation=cv2.INTER_LINEAR
            )
        has_gt = np.stack(qmasks).sum() > 0
        results[qid] = {
            "pred_128": pred_128,
            "pred_vol": pred_vol,
            "masks": qmasks,
            "images": qslices,
            "original_shape": orig_shape,
            "has_gt": has_gt,
        }
        if verbose:
            print("done")
    return results


def compute_dice(results: dict, threshold: float = 0.5) -> dict:
    """
    Compute Dice when ground truth is available.
    - single: {query_id: data} -> {query_id: dice or None}
    - multi:  {query_id: {n: data}} -> {query_id: {n: dice or None}}
    Binarizes predictions with pred_128 > threshold. Returns None for query cases without GT.
    """
    if not results:
        return {}
    first = next(iter(results.values()))
    multi = isinstance(first, dict) and all(isinstance(k, int) for k in first.keys())
    scores = {}
    for qid, val in results.items():
        if multi:
            scores[qid] = {}
            for n, data in val.items():
                if not data.get("has_gt", True):
                    scores[qid][n] = None
                    continue
                pred_bin = (data["pred_128"] > threshold).astype(np.float32)
                gt = np.stack(data["masks"], axis=-1).astype(np.float32)
                inter = (pred_bin * gt).sum()
                dice = 2 * inter / (pred_bin.sum() + gt.sum() + 1e-8)
                scores[qid][n] = float(dice)
        else:
            if not val.get("has_gt", True):
                scores[qid] = None
                continue
            pred_bin = (val["pred_128"] > threshold).astype(np.float32)
            gt = np.stack(val["masks"], axis=-1).astype(np.float32)
            inter = (pred_bin * gt).sum()
            dice = 2 * inter / (pred_bin.sum() + gt.sum() + 1e-8)
            scores[qid] = float(dice)
    return scores
