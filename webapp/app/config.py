"""Load webapp settings from config.yaml and resolve paths against the repo root."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from universeg.predict_utils import repo_root, resolve_config_paths

WEBAPP_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = WEBAPP_ROOT / "config.yaml"


def load_settings(config_path: Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    root = repo_root()
    cfg = dict(raw)
    cfg["_webapp_root"] = str(WEBAPP_ROOT)
    cfg["_repo_root"] = str(root)

    resolve_config_paths(cfg, root)

    repo_rel = (cfg.get("repo_root") or "..").strip()
    if repo_rel and not Path(repo_rel).is_absolute():
        cfg["repo_root"] = str((WEBAPP_ROOT / repo_rel).resolve())

    jobs_dir = cfg.get("jobs_dir", "webapp/storage/jobs")
    if not Path(jobs_dir).is_absolute():
        cfg["jobs_dir"] = str((root / jobs_dir).resolve())

    db_path = cfg.get("db_path", "webapp/storage/jobs.db")
    if not Path(db_path).is_absolute():
        cfg["db_path"] = str((root / db_path).resolve())

    cfg["support_case_ids"] = [str(x) for x in cfg.get("support_case_ids", [])]
    cfg["modalities"] = list(cfg.get("modalities", ["t1", "t2", "flair", "t1ce"]))
    cfg["tumor_parts"] = [str(p) for p in cfg.get("tumor_parts", ["1", "2", "4"])]
    cfg["part_fusion_weights"] = {
        str(p): {str(m): float(w) for m, w in v.items()}
        for p, v in cfg.get("part_fusion_weights", {}).items()
    }
    cfg["output_label_remap"] = {str(k): int(v) for k, v in cfg.get("output_label_remap", {}).items()}
    cfg["part_priority"] = [str(p) for p in cfg.get("part_priority", ["2", "1", "4"])]
    cors_origins = list(cfg.get("cors_origins", ["http://localhost:3000", "http://localhost:5173"]))
    extra = os.environ.get("CORS_ORIGINS", "").strip()
    if extra:
        cors_origins.extend(x.strip() for x in extra.split(",") if x.strip())
    cfg["cors_origins"] = cors_origins
    cfg["upload_max_mb"] = int(cfg.get("upload_max_mb", 512))
    token = (
        cfg.get("hf_token")
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    cfg["hf_token"] = token.strip() if isinstance(token, str) and token.strip() else None
    return cfg
