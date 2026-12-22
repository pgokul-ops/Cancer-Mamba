"""
src/utils/registry.py

Append-only experiment tracking registry (JSONL + CSV) for OV-Augment.
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd


def compute_config_hash(cfg: Dict[str, Any]) -> str:
    serialized = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()[:12]


def append_registry_record(runs_dir: Path, record: Dict[str, Any]) -> None:
    runs_dir.mkdir(parents=True, exist_ok=True)
    record = {"recorded_at": datetime.now(timezone.utc).isoformat(), **record}

    jsonl_path = runs_dir / "experiment_registry.jsonl"
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    flat = {
        "recorded_at": record["recorded_at"],
        "experiment_id": record.get("experiment_id"),
        "augmentation_method": record.get("augmentation_method"),
        "expansion_factor": record.get("expansion_factor"),
        "fold": record.get("fold"),
        "seed": record.get("seed"),
        "config_hash": record.get("config_hash"),
        "manifest_hash": record.get("manifest_hash"),
        "status": record.get("status"),
        "git_commit": record.get("git_commit"),
        "patient_roc_auc": record.get("metrics", {}).get("roc_auc"),
        "patient_pr_auc": record.get("metrics", {}).get("pr_auc"),
        "patient_brier": record.get("metrics", {}).get("brier_score"),
        "train_duration_sec": record.get("compute_consumption", {}).get("train_duration_sec"),
        "peak_vram_mb": record.get("compute_consumption", {}).get("peak_vram_mb"),
        "artifact_dir": record.get("artifact_paths", {}).get("run_dir"),
    }
    csv_path = runs_dir / "experiment_registry.csv"
    df_new = pd.DataFrame([flat])
    if csv_path.exists():
        df_new.to_csv(csv_path, mode="a", header=False, index=False)
    else:
        df_new.to_csv(csv_path, index=False)

