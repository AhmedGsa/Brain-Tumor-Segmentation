#!/usr/bin/env python3
"""
Resumable BraTS2023-GLI final evaluation (notebook: universeg-final-evaluation-gli-umap.ipynb).

Saves one .npz per case after inference so a crash does not lose hours of work.

Examples:
  python scripts/run_final_eval_gli.py --config configs/config-final-evaluation-gli.yaml
  python scripts/run_final_eval_gli.py --config configs/config-final-evaluation-gli.yaml \\
      --resume /path/to/checkpoint_dir
  python scripts/run_final_eval_gli.py --config configs/config-final-evaluation-gli.yaml \\
      --only wt,parts --checkpoint-dir /fixed/checkpoints/gli_run1
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from universeg.final_eval_gli import (  # noqa: E402
    MODALITIES_DEFAULT,
    assert_slices_ready,
    build_medsiglip,
    build_resnet18,
    checkpoint_case_path,
    discover_case_dirs,
    dice_for_result,
    embed_medsiglip_slices,
    embed_resnet_slices,
    flush_dice_json,
    fuse_case_from_checkpoints,
    get_all_support_slices_for_part,
    get_fold_split,
    list_completed_cases,
    load_pred_checkpoint,
    load_umap_folds,
    make_embed_diverse_selector,
    read_json,
    run_multimodal_slicing,
    run_part_volume_segmentation,
    run_volume_segmentation,
    save_pred_checkpoint,
    setup_wt_pool_selector,
    write_json_atomic,
)
from universeg.predict_utils import load_case, load_model, repo_root, resolve_config_paths  # noqa: E402

PART_NAMES = {"1": "necrosis", "2": "edema", "4": "enhancing"}
STAGES = ("slice", "wt", "parts", "fuse", "summary", "viz", "export")


def _ensure_repo():
    p = ROOT / "ensure_repo_path.py"
    if p.is_file():
        exec(compile(p.read_text(encoding="utf-8"), str(p), "exec"), {"__name__": "__main__"})


def parse_args():
    p = argparse.ArgumentParser(description="Resumable GLI final evaluation")
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "config-final-evaluation-gli.yaml")
    p.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Existing checkpoint directory (same as --checkpoint-dir)",
    )
    p.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Where to write checkpoints (default: output_dir/checkpoints/<timestamp> or config checkpoint_dir)",
    )
    p.add_argument("--only", type=str, default="all", help=f"Comma-separated stages: {','.join(STAGES)} or 'all'")
    p.add_argument("--skip-slice", action="store_true", help="Skip slicing (npz must already exist)")
    p.add_argument("--max-query-cases", type=int, default=None, help="Limit query patients (debug)")
    return p.parse_args()


def resolve_stages(only: str) -> set[str]:
    if only.strip().lower() == "all":
        return set(STAGES)
    return {s.strip().lower() for s in only.split(",") if s.strip()}


def resolve_checkpoint_dir(config: dict, resume: Path | None, ckpt_arg: Path | None) -> Path:
    if resume is not None:
        return resume.resolve()
    if ckpt_arg is not None:
        return ckpt_arg.resolve()
    cfg_dir = (config.get("checkpoint_dir") or "").strip()
    if cfg_dir:
        return Path(cfg_dir).resolve()
    out = Path(config["output_dir"])
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return (out / "checkpoints" / stamp).resolve()


def init_meta(ckpt_dir: Path, config: dict, cfg_path: Path, support_ids, query_ids) -> dict:
    meta_path = ckpt_dir / "meta.json"
    if meta_path.is_file():
        meta = read_json(meta_path)
        if set(meta.get("query_ids", [])) != set(query_ids):
            print("WARNING: query_ids in meta.json differ from current fold split.")
        return meta
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "config_path": str(cfg_path.resolve()),
        "support_fold": int(config["support_fold"]),
        "query_folds": [int(x) for x in config["query_folds"]],
        "support_ids": support_ids,
        "query_ids": query_ids,
        "modalities": list(config.get("modalities", MODALITIES_DEFAULT)),
        "tumor_parts": [str(p) for p in config["tumor_parts"]],
        "part_weights": config["part_fusion_weights"],
        "wt_modality": str(config.get("wt_modality", "flair")),
        "dice_threshold": float(config.get("dice_threshold", 0.5)),
    }
    write_json_atomic(meta_path, meta)
    return meta


def stage_slice(config, case_dirs, all_ids, modalities, slices_base):
    print("\n=== Stage: slice ===")
    stats = run_multimodal_slicing(
        case_dirs,
        slices_base,
        modalities,
        min_nonzero_ratio=float(config.get("slice_min_nonzero_ratio", 0.10)),
        skip_existing=bool(config.get("skip_existing_slices", True)),
        verbose=True,
    )
    for m, n in stats.items():
        print(f"  {m}: {n}/{len(all_ids)} npz")
    assert_slices_ready(all_ids, slices_base, modalities)
    print("Slicing OK.")


def stage_wt(config, ckpt_dir, support_ids, query_ids, model, device, dice_threshold, flush_every):
    print("\n=== Stage: wt ===")
    wt_mod = str(config.get("wt_modality", "flair"))
    slices_base = Path(config["slices_base"])
    wt_dir = slices_base / f"slices_{wt_mod}"
    assert_slices_ready(support_ids + query_ids, slices_base, [wt_mod])

    med_model, med_proc, med_dtype = build_medsiglip(config, device)

    def med_embed(lst):
        return embed_medsiglip_slices(
            lst,
            med_model,
            med_proc,
            device,
            med_dtype,
            int(config.get("medsiglip_embed_batch_size", 8)),
            int(config.get("medsiglip_image_size", 448)),
        )

    print("Building WT support pool + MedSigLIP selector...")
    pool_cache = ckpt_dir / "wt_pool_cache.npz"
    pool_slices, pool_masks, wt_select = setup_wt_pool_selector(
        support_ids, wt_dir, config, med_embed, cache_path=pool_cache
    )
    print(f"  pool size: {len(pool_slices)} slices")

    done = list_completed_cases(ckpt_dir, "wt")
    dice_path = ckpt_dir / "dice_wt.json"
    dice_table = read_json(dice_path) if dice_path.is_file() else {}
    pending = [q for q in query_ids if q not in done]
    print(f"WT: {len(done)} done, {len(pending)} remaining")

    for qi, qid in enumerate(pending):
        if qi % 10 == 0:
            print(f"  [{qi + 1}/{len(pending)}] {qid}...", flush=True)
        r = run_volume_segmentation(model, device, qid, wt_dir, pool_slices, pool_masks, wt_select, med_embed)
        r["case_id"] = qid
        out = checkpoint_case_path(ckpt_dir, "wt", qid)
        save_pred_checkpoint(out, r)
        score = dice_for_result(r, dice_threshold)
        dice_table[qid] = score
        if (qi + 1) % flush_every == 0:
            flush_dice_json(dice_path, dice_table)
    flush_dice_json(dice_path, dice_table)
    vals = [v for v in dice_table.values() if v is not None]
    if vals:
        print(f"WT mean Dice: {np.mean(vals):.4f} (n={len(vals)})")


def stage_parts(config, ckpt_dir, support_ids, query_ids, model, device, tumor_parts, modalities, part_weights, dice_threshold, flush_every):
    print("\n=== Stage: parts ===")
    slices_base = Path(config["slices_base"])
    device_embed = device
    resnet = build_resnet18(device_embed)
    img_size = int(config.get("embed_image_size", 224))
    ebatch = int(config.get("embed_batch_size", 32))

    def res_embed(lst):
        return embed_resnet_slices(lst, resnet, device_embed, ebatch, img_size)

    enforce = bool(config.get("enforce_part_ratio_on_final_support", True))

    for part in tumor_parts:
        pname = PART_NAMES.get(part, part)
        print(f"\n--- Part {part} ({pname}) ---")
        for mod in modalities:
            w = float(part_weights.get(part, {}).get(mod, 0))
            if w <= 0:
                print(f"  skip {mod} (weight 0)")
                continue
            sdir = slices_base / f"slices_{mod}"
            done = list_completed_cases(ckpt_dir, "parts", part=part, mod=mod)
            pending = [q for q in query_ids if q not in done]
            dice_path = ckpt_dir / "dice_parts" / f"p{part}" / f"{mod}.json"
            dice_table = read_json(dice_path) if dice_path.is_file() else {}

            if pending:
                print(f"  {mod}: pool + infer ({len(pending)} cases, {len(done)} already done)")
                pool_sl, pool_mk = get_all_support_slices_for_part(support_ids, sdir, part)
                pool_cache = ckpt_dir / "parts_pool" / f"p{part}" / f"{mod}.npz"
                if pool_cache.is_file():
                    pool_emb_p = np.load(pool_cache)["pool_emb"].astype(np.float32)
                else:
                    pool_emb_p = res_embed(pool_sl)
                    pool_cache.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(pool_cache, pool_emb=pool_emb_p.astype(np.float32))
                sel_fn = make_embed_diverse_selector(pool_emb_p, pool_mk, config, enforce_part_ratio=enforce)
            else:
                print(f"  {mod}: all {len(query_ids)} cases done")
                continue

            for qi, qid in enumerate(pending):
                if qi % 25 == 0:
                    print(f"    {qid} ({qi + 1}/{len(pending)})", flush=True)
                r = run_part_volume_segmentation(
                    model, device, qid, sdir, part, pool_sl, pool_mk, sel_fn, res_embed
                )
                out = checkpoint_case_path(ckpt_dir, "parts", qid, part=part, mod=mod)
                save_pred_checkpoint(out, r)
                dice_table[qid] = dice_for_result(r, dice_threshold)
                if (qi + 1) % flush_every == 0:
                    flush_dice_json(dice_path, dice_table)
            flush_dice_json(dice_path, dice_table)


def stage_fuse(config, ckpt_dir, query_ids, tumor_parts, modalities, part_weights, dice_threshold, flush_every):
    print("\n=== Stage: fuse ===")
    for part in tumor_parts:
        weights = {str(m): float(w) for m, w in part_weights.get(part, part_weights.get(str(part), {})).items()}
        active_mods = [m for m in modalities if weights.get(m, 0) > 0]
        if not active_mods:
            continue
        done = list_completed_cases(ckpt_dir, "fused", part=part)
        pending = [q for q in query_ids if q not in done]
        dice_path = ckpt_dir / "dice_fused" / f"p{part}.json"
        dice_table = read_json(dice_path) if dice_path.is_file() else {}
        print(f"Part {part}: fuse {len(pending)} cases ({len(done)} done)")

        for qi, qid in enumerate(pending):
            missing_mod = [
                m
                for m in active_mods
                if not checkpoint_case_path(ckpt_dir, "parts", qid, part=part, mod=m).is_file()
            ]
            if missing_mod:
                raise FileNotFoundError(
                    f"Part {part} {qid}: missing modality checkpoints {missing_mod}. Run --only parts first."
                )
            fused = fuse_case_from_checkpoints(ckpt_dir, part, qid, active_mods, weights)
            out = checkpoint_case_path(ckpt_dir, "fused", qid, part=part)
            save_pred_checkpoint(out, fused)
            dice_table[qid] = dice_for_result(fused, dice_threshold)
            if (qi + 1) % flush_every == 0:
                flush_dice_json(dice_path, dice_table)
        flush_dice_json(dice_path, dice_table)
        vals = [v for v in dice_table.values() if v is not None]
        if vals:
            print(f"  Part {part} mean Dice: {np.mean(vals):.4f}")


def stage_summary(ckpt_dir, meta, tumor_parts):
    print("\n=== Stage: summary ===")
    dice_threshold = float(meta.get("dice_threshold", 0.5))
    wt_dice = read_json(ckpt_dir / "dice_wt.json") if (ckpt_dir / "dice_wt.json").is_file() else {}
    wt_vals = [v for v in wt_dice.values() if v is not None]
    part_mean = {}
    for part in tumor_parts:
        p = ckpt_dir / "dice_fused" / f"p{part}.json"
        if p.is_file():
            vals = [v for v in read_json(p).values() if v is not None]
            part_mean[part] = float(np.mean(vals)) if vals else None
    summary = {
        "support_fold": meta["support_fold"],
        "query_folds": meta["query_folds"],
        "n_support": len(meta["support_ids"]),
        "n_query": len(meta["query_ids"]),
        "dice_threshold": dice_threshold,
        "wt_mean_dice": float(np.mean(wt_vals)) if wt_vals else None,
        "part_mean_dice": part_mean,
        "part_weights": meta["part_weights"],
        "checkpoint_dir": str(ckpt_dir),
    }
    write_json_atomic(ckpt_dir / "dice_summary.json", summary)
    print(f"WT mean Dice: {summary['wt_mean_dice']}")
    for part, m in part_mean.items():
        print(f"  Part {part}: {m}")
    print(f"Saved {ckpt_dir / 'dice_summary.json'}")


def stage_viz(config, ckpt_dir, meta, query_ids, tumor_parts, part_weights):
    print("\n=== Stage: viz ===")
    import matplotlib.pyplot as plt

    dice_threshold = float(meta.get("dice_threshold", 0.5))
    n_best = int(config.get("n_viz_best", 3))
    n_worst = int(config.get("n_viz_worst", 3))
    viz_dir = ckpt_dir / "viz"
    viz_dir.mkdir(exist_ok=True)
    slices_base = Path(config["slices_base"])

    def save_viz(qid, part, result, tag, mod_img=None):
        pred = result["pred_128"]
        masks = result["masks"]
        si = pred.shape[2] // 2
        fig, axs = plt.subplots(1, 4, figsize=(12, 3))
        axs[0].imshow(mod_img[si] if mod_img is not None else np.zeros((128, 128)), cmap="gray")
        axs[0].set_title("MRI")
        axs[1].imshow(masks[si], cmap="gray")
        axs[1].set_title("GT")
        axs[2].imshow(pred[:, :, si], cmap="hot", vmin=0, vmax=1)
        axs[2].set_title("Pred")
        axs[3].imshow(pred[:, :, si] > dice_threshold, cmap="gray")
        axs[3].set_title("Bin")
        for ax in axs:
            ax.axis("off")
        d = dice_for_result(result, dice_threshold)
        plt.suptitle(f"{tag} | {qid} part={part} Dice={d:.3f}" if d is not None else f"{tag} | {qid}")
        safe = qid.replace("/", "_")
        fig.savefig(viz_dir / f"{tag}_{part}_{safe}.png", dpi=120, bbox_inches="tight")
        plt.close(fig)

    wt_dice = read_json(ckpt_dir / "dice_wt.json")
    ranked_wt = sorted(query_ids, key=lambda q: wt_dice.get(q) or -1, reverse=True)
    for qid in ranked_wt[:n_best]:
        r = load_pred_checkpoint(checkpoint_case_path(ckpt_dir, "wt", qid), qid)
        save_viz(qid, "wt", r, "best_wt")
    for qid in ranked_wt[-n_worst:]:
        r = load_pred_checkpoint(checkpoint_case_path(ckpt_dir, "wt", qid), qid)
        save_viz(qid, "wt", r, "worst_wt")

    for part in tumor_parts:
        fd = ckpt_dir / "dice_fused" / f"p{part}.json"
        if not fd.is_file():
            continue
        pdice = read_json(fd)
        ranked = sorted(query_ids, key=lambda q: pdice.get(q) or -1, reverse=True)
        wdict = part_weights.get(part, part_weights.get(str(part), {}))
        mod = max(wdict, key=lambda m: float(wdict.get(m, 0)))
        sdir = slices_base / f"slices_{mod}"
        for qid in ranked[:n_best]:
            r = load_pred_checkpoint(checkpoint_case_path(ckpt_dir, "fused", qid, part=part), qid)
            qd = load_case(qid, sdir)
            imgs = [qd["images"][i] for i in range(len(qd["images"]))]
            save_viz(qid, part, r, "best", imgs)
        for qid in ranked[-n_worst:]:
            r = load_pred_checkpoint(checkpoint_case_path(ckpt_dir, "fused", qid, part=part), qid)
            qd = load_case(qid, sdir)
            imgs = [qd["images"][i] for i in range(len(qd["images"]))]
            save_viz(qid, part, r, "worst", imgs)
    print(f"Visualizations -> {viz_dir}")


def stage_export(config, ckpt_dir, meta, query_ids, tumor_parts):
    print("\n=== Stage: export ===")
    if not config.get("save_predictions", True):
        print("save_predictions=false, skip export")
        return
    out_root = Path(config["output_dir"])
    stamp = meta.get("created", datetime.now().isoformat()).replace(":", "-").replace("T", "_")[:19]
    run_out = out_root / "history" / stamp
    run_out.mkdir(parents=True, exist_ok=True)

    for qid in query_ids:
        wt_p = checkpoint_case_path(ckpt_dir, "wt", qid)
        if wt_p.is_file():
            r = load_pred_checkpoint(wt_p, qid)
            np.savez_compressed(run_out / f"{qid}_wt_fused.npz", pred_128=r["pred_128"])
        for part in tumor_parts:
            fp = checkpoint_case_path(ckpt_dir, "fused", qid, part=part)
            if fp.is_file():
                r = load_pred_checkpoint(fp, qid)
                np.savez_compressed(run_out / f"{qid}_part{part}_fused.npz", pred_128=r["pred_128"])

    for name in ("dice_summary.json", "dice_wt.json", "meta.json"):
        src = ckpt_dir / name
        if src.is_file():
            shutil.copy2(src, run_out / name)
    if (ckpt_dir / "viz").is_dir():
        dst_viz = run_out / "viz"
        if dst_viz.exists():
            shutil.rmtree(dst_viz)
        shutil.copytree(ckpt_dir / "viz", dst_viz)

    with open(run_out / "support_query_ids.txt", "w", encoding="utf-8") as f:
        f.write("support:\n")
        f.write("\n".join(meta["support_ids"]))
        f.write("\n\nquery:\n")
        f.write("\n".join(meta["query_ids"]))
    print(f"Exported -> {run_out}")


def main():
    _ensure_repo()
    args = parse_args()
    stages = resolve_stages(args.only)
    cfg_path = args.config.resolve()
    with open(cfg_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    resolve_config_paths(config, repo_root())

    ckpt_dir = resolve_checkpoint_dir(config, args.resume, args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    flush_every = max(1, int(config.get("checkpoint_flush_every", 1)))

    folds_path = repo_root() / config["umap_folds_json"]
    if not folds_path.is_file():
        folds_path = Path(config["umap_folds_json"])
    folds_data = load_umap_folds(folds_path)
    support_ids, query_ids = get_fold_split(
        folds_data, int(config["support_fold"]), config["query_folds"]
    )
    if args.max_query_cases is not None:
        query_ids = query_ids[: args.max_query_cases]

    all_ids = sorted(set(support_ids) | set(query_ids))
    case_dirs = discover_case_dirs(Path(config["raw_data_dir"]), all_ids)
    modalities = list(config.get("modalities", MODALITIES_DEFAULT))
    tumor_parts = [str(p) for p in config["tumor_parts"]]
    part_weights = {
        str(p): {str(m): float(w) for m, w in v.items()} for p, v in config["part_fusion_weights"].items()
    }
    dice_threshold = float(config.get("dice_threshold", 0.5))

    meta = init_meta(ckpt_dir, config, cfg_path, support_ids, query_ids)

    print("Final evaluation GLI (script)")
    print(f"  config: {cfg_path}")
    print(f"  checkpoint_dir: {ckpt_dir}")
    print(f"  stages: {sorted(stages)}")
    print(f"  support: {len(support_ids)}  query: {len(query_ids)}")

    slices_base = Path(config["slices_base"])

    if "slice" in stages and not args.skip_slice:
        stage_slice(config, case_dirs, all_ids, modalities, slices_base)
    elif "slice" not in stages or args.skip_slice:
        if "wt" in stages or "parts" in stages:
            assert_slices_ready(all_ids, slices_base, modalities)

    need_model = bool(stages & {"wt", "parts"})
    model = device = None
    if need_model:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, _ = load_model(config["checkpoint"])
        model = model.to(device)

    if "wt" in stages:
        stage_wt(config, ckpt_dir, support_ids, query_ids, model, device, dice_threshold, flush_every)

    if "parts" in stages:
        stage_parts(
            config,
            ckpt_dir,
            support_ids,
            query_ids,
            model,
            device,
            tumor_parts,
            modalities,
            part_weights,
            dice_threshold,
            flush_every,
        )

    if "fuse" in stages:
        stage_fuse(config, ckpt_dir, query_ids, tumor_parts, modalities, part_weights, dice_threshold, flush_every)

    if "summary" in stages:
        stage_summary(ckpt_dir, meta, tumor_parts)

    if "viz" in stages and config.get("save_comparison_images", True):
        stage_viz(config, ckpt_dir, meta, query_ids, tumor_parts, part_weights)

    if "export" in stages:
        stage_export(config, ckpt_dir, meta, query_ids, tumor_parts)

    print("\nDone. To resume after a crash:")
    print(f"  python scripts/run_final_eval_gli.py --config {cfg_path} --resume {ckpt_dir}")


if __name__ == "__main__":
    main()
