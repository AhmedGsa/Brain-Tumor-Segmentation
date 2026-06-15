"""
Frozen UniverSeg inference pipeline for uploaded multimodal MRI.

WT: MedSigLIP + pool-cluster on FLAIR.
Parts 1/2/4: ResNet embed-diverse per modality + weighted fusion.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import nibabel as nib
import numpy as np
import torch

from universeg.final_eval_gli import (
    MODALITIES_DEFAULT,
    build_medsiglip,
    build_resnet18,
    embed_medsiglip_slices,
    embed_resnet_slices,
    fuse_modality_predictions,
    get_all_support_slices_for_part,
    make_embed_diverse_selector,
    process_gli_case,
    run_part_volume_segmentation,
    run_volume_segmentation,
    save_slice_npz,
    setup_wt_pool_selector,
)
from universeg.predict_utils import load_model

PART_NAMES = {"1": "necrosis", "2": "edema", "4": "enhancing"}


def _save_upload_niftis(case_dir: Path, case_id: str, modality_paths: dict[str, Path]) -> None:
    case_dir.mkdir(parents=True, exist_ok=True)
    for mod, src in modality_paths.items():
        dst = case_dir / f"{case_id}_{mod}.nii.gz"
        shutil.copy2(src, dst)


def _slice_query_case(
    case_dir: Path,
    case_id: str,
    slices_base: Path,
    modalities: list[str],
    min_nonzero_ratio: float,
) -> dict[str, Any]:
    meta: dict[str, Any] = {"modalities": {}, "affine": None, "original_shape": None}
    for mod in modalities:
        out = slices_base / f"slices_{mod}" / f"{case_id}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        data = process_gli_case(case_dir, mod, min_nonzero_ratio)
        if data is None:
            raise RuntimeError(f"No valid slices extracted for modality '{mod}'")
        save_slice_npz(data, out)
        nii_path = case_dir / f"{case_id}_{mod}.nii.gz"
        if nii_path.is_file() and meta["affine"] is None:
            nii = nib.load(str(nii_path))
            meta["affine"] = nii.affine.astype(np.float64)
            meta["original_shape"] = tuple(int(x) for x in data["original_shape"])
        meta["modalities"][mod] = {
            "n_slices": int(data["images"].shape[0]),
            "z_indices": [int(z) for z in data["z_indices"]],
        }
    return meta


def _pred_128_to_volume(pred_128: np.ndarray, z_indices: list[int], original_shape: tuple[int, ...]) -> np.ndarray:
    h, w, d = (int(x) for x in original_shape)
    pred_vol = np.zeros((h, w, d), dtype=np.float32)
    for j, z in enumerate(z_indices):
        if j >= pred_128.shape[2]:
            break
        pred_vol[:, :, int(z)] = cv2.resize(pred_128[:, :, j], (w, h), interpolation=cv2.INTER_LINEAR)
    return pred_vol


def _build_label_volume(
    wt_vol: np.ndarray,
    parts_vol: dict[str, np.ndarray],
    orig_shape: tuple[int, ...],
    cfg: dict[str, Any],
) -> np.ndarray:
    whole_thr = float(cfg.get("whole_threshold", cfg.get("dice_threshold", 0.5)))
    part_thr = float(cfg.get("part_threshold", cfg.get("dice_threshold", 0.5)))
    intersect_wt = bool(cfg.get("intersect_with_whole_tumor", True))
    label_remap = cfg.get("output_label_remap", {"1": 1, "2": 2, "4": 3})
    part_priority = list(cfg.get("part_priority", ["2", "1", "4"]))
    tumor_parts = [str(p) for p in cfg.get("tumor_parts", ["1", "2", "4"])]

    label_vol = np.zeros(orig_shape, dtype=np.uint8)
    wt_bin = wt_vol > whole_thr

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
        out_lab = int(label_remap.get(p, int(p)))
        label_vol[bin_p] = out_lab
    return label_vol


class SegmentationEngine:
    """Loads support pools and models once; runs per-upload inference."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.device: torch.device | None = None
        self.model = None
        self.med_embed = None
        self.res_embed = None
        self.wt_select = None
        self.wt_pool_slices = None
        self.wt_pool_masks = None
        self.part_routes: dict[str, dict[str, Any]] = {}
        self._ready = False

    @property
    def is_ready(self) -> bool:
        return self._ready

    def warmup(self) -> None:
        if self._ready:
            return

        cfg = self.cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _ = load_model(cfg["checkpoint"])
        self.model.to(self.device)

        med_model, med_proc, med_dtype = build_medsiglip(cfg, self.device)

        def med_embed(lst):
            return embed_medsiglip_slices(
                lst,
                med_model,
                med_proc,
                self.device,
                med_dtype,
                int(cfg.get("medsiglip_embed_batch_size", 8)),
                int(cfg.get("medsiglip_image_size", 448)),
            )

        self.med_embed = med_embed

        resnet = build_resnet18(self.device)
        img_size = int(cfg.get("embed_image_size", 224))
        ebatch = int(cfg.get("embed_batch_size", 32))

        def res_embed(lst):
            return embed_resnet_slices(lst, resnet, self.device, ebatch, img_size)

        self.res_embed = res_embed

        support_ids = cfg["support_case_ids"]
        support_base = Path(cfg["support_slices_base"])
        wt_mod = str(cfg.get("wt_modality", "flair"))
        wt_dir = support_base / f"slices_{wt_mod}"

        self.wt_pool_slices, self.wt_pool_masks, self.wt_select = setup_wt_pool_selector(
            support_ids,
            wt_dir,
            cfg,
            self.med_embed,
            cache_path=None,
        )

        modalities = list(cfg.get("modalities", MODALITIES_DEFAULT))
        tumor_parts = [str(p) for p in cfg["tumor_parts"]]
        part_weights = cfg["part_fusion_weights"]
        enforce = bool(cfg.get("enforce_part_ratio_on_final_support", True))

        self.part_routes = {}
        for part in tumor_parts:
            self.part_routes[part] = {}
            for mod in modalities:
                if float(part_weights.get(part, {}).get(mod, 0)) <= 0:
                    continue
                sdir = support_base / f"slices_{mod}"
                pool_sl, pool_mk = get_all_support_slices_for_part(support_ids, sdir, part)
                pool_emb = self.res_embed(pool_sl)
                sel_fn = make_embed_diverse_selector(pool_emb, pool_mk, cfg, enforce_part_ratio=enforce)
                self.part_routes[part][mod] = {
                    "pool_slices": pool_sl,
                    "pool_masks": pool_mk,
                    "select_fn": sel_fn,
                }

        self._ready = True

    def run_job(self, job_dir: Path, case_id: str, modality_paths: dict[str, Path]) -> dict[str, Any]:
        self.warmup()
        assert self.model is not None and self.device is not None
        assert self.med_embed is not None and self.res_embed is not None
        assert self.wt_select is not None

        cfg = self.cfg
        job_dir = Path(job_dir)
        nifti_dir = job_dir / "nifti" / case_id
        slices_dir = job_dir / "slices"
        out_dir = job_dir / "output"
        out_dir.mkdir(parents=True, exist_ok=True)

        _save_upload_niftis(nifti_dir, case_id, modality_paths)
        slice_meta = _slice_query_case(
            nifti_dir,
            case_id,
            slices_dir,
            list(cfg.get("modalities", MODALITIES_DEFAULT)),
            float(cfg.get("slice_min_nonzero_ratio", 0.10)),
        )

        wt_mod = str(cfg.get("wt_modality", "flair"))
        wt_query_dir = slices_dir / f"slices_{wt_mod}"
        wt_result = run_volume_segmentation(
            self.model,
            self.device,
            case_id,
            wt_query_dir,
            self.wt_pool_slices,
            self.wt_pool_masks,
            self.wt_select,
            self.med_embed,
        )

        tumor_parts = [str(p) for p in cfg["tumor_parts"]]
        part_weights = cfg["part_fusion_weights"]
        modalities = list(cfg.get("modalities", MODALITIES_DEFAULT))
        part_modality_preds: dict[str, dict[str, dict]] = {p: {} for p in tumor_parts}
        fused_results: dict[str, dict] = {}

        for part in tumor_parts:
            for mod, route in self.part_routes.get(part, {}).items():
                query_sdir = slices_dir / f"slices_{mod}"
                r = run_part_volume_segmentation(
                    self.model,
                    self.device,
                    case_id,
                    query_sdir,
                    part,
                    route["pool_slices"],
                    route["pool_masks"],
                    route["select_fn"],
                    self.res_embed,
                )
                part_modality_preds[part][mod] = {case_id: r}

            active_mods = [m for m in modalities if float(part_weights.get(part, {}).get(m, 0)) > 0]
            ref_mod = max(active_mods, key=lambda m: float(part_weights[part].get(m, 0)))
            fused_results[part] = fuse_modality_predictions(
                part_modality_preds[part],
                active_mods,
                part_weights[part],
                case_id,
                ref_modality=ref_mod,
            )

        orig_shape = tuple(int(x) for x in slice_meta["original_shape"])
        affine = slice_meta["affine"]
        if affine is None:
            raise RuntimeError("Could not read NIfTI affine from uploaded volumes")

        wt_z = [int(z) for z in wt_result["z_indices"]]
        wt_vol = _pred_128_to_volume(wt_result["pred_128"], wt_z, orig_shape)

        parts_vol: dict[str, np.ndarray] = {}
        for part in tumor_parts:
            z_idx = [int(z) for z in fused_results[part]["z_indices"]]
            parts_vol[part] = _pred_128_to_volume(fused_results[part]["pred_128"], z_idx, orig_shape)

        label_vol = _build_label_volume(wt_vol, parts_vol, orig_shape, cfg)

        label_path = out_dir / "segmentation.nii.gz"
        nib.save(nib.Nifti1Image(label_vol.astype(np.uint8), affine), str(label_path))

        wt_prob_path = out_dir / "whole_tumour_probability.nii.gz"
        nib.save(nib.Nifti1Image(wt_vol.astype(np.float32), affine), str(wt_prob_path))

        for part in tumor_parts:
            pname = PART_NAMES.get(part, part)
            p_path = out_dir / f"{pname}_probability.nii.gz"
            nib.save(nib.Nifti1Image(parts_vol[part].astype(np.float32), affine), str(p_path))

        ref_mod = str(cfg.get("wt_modality", "flair"))
        modalities_list = list(cfg.get("modalities", MODALITIES_DEFAULT))
        for mod in modalities_list:
            src = nifti_dir / f"{case_id}_{mod}.nii.gz"
            dst = out_dir / f"mri_{mod}.nii.gz"
            if src.is_file():
                shutil.copy2(src, dst)

        ref_mri_path = out_dir / "reference_mri.nii.gz"
        ref_src = out_dir / f"mri_{ref_mod}.nii.gz"
        if ref_src.is_file() and not ref_mri_path.is_file():
            shutil.copy2(ref_src, ref_mri_path)

        summary = {
            "case_id": case_id,
            "original_shape": list(orig_shape),
            "wt_slices": len(wt_z),
            "label_counts": {
                str(lab): int((label_vol == lab).sum()) for lab in [0, 1, 2, 3, 4]
            },
            "parts": {
                PART_NAMES.get(p, p): {
                    "n_fused_slices": int(fused_results[p]["pred_128"].shape[2]),
                    "fusion_weights": part_weights[p],
                }
                for p in tumor_parts
            },
        }
        with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        outputs: dict[str, str] = {
                "segmentation": str(label_path),
                "whole_tumour_probability": str(wt_prob_path),
                **{
                    f"{PART_NAMES.get(p, p)}_probability": str(
                        out_dir / f"{PART_NAMES.get(p, p)}_probability.nii.gz"
                    )
                    for p in tumor_parts
                },
            }
        for mod in modalities_list:
            mri_out = out_dir / f"mri_{mod}.nii.gz"
            if mri_out.is_file():
                outputs[f"mri_{mod}"] = str(mri_out)
        if ref_mri_path.is_file():
            outputs["reference_mri"] = str(ref_mri_path)

        return {
            "summary": summary,
            "outputs": outputs,
            "slice_meta": slice_meta,
        }
