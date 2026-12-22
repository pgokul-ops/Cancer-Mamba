"""
src/data/manifest.py

Immutable dataset manifest schema, checksums, and strict patient-level leakage guards.
"""

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import pandas as pd


@dataclass
class ManifestEntry:
    volume_id: str
    patient_id: Optional[str]
    source_volume_ids: List[str]
    fold: int
    split: str  # "train" | "val" | "test"
    label: float  # binary 0/1 or soft target in [0, 1]
    is_synthetic: bool
    augmentation_method: str  # "A0", "A1", "A2", ...
    augmentation_params: Dict[str, Any] = field(default_factory=dict)
    seed: Optional[int] = None
    generator_checkpoint_id: Optional[str] = None
    file_path: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_manifest_checksum(entries: Sequence[ManifestEntry]) -> str:
    """Computes a deterministic SHA-256 checksum over canonicalized manifest entries."""
    payload = [e.to_dict() for e in sorted(entries, key=lambda x: (x.fold, x.split, x.volume_id))]
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def verify_no_leakage(
    entries: Sequence[ManifestEntry],
    val_folds: Optional[Sequence[int]] = None,
) -> None:
    """
    Strict leakage guard. Fails immediately with ValueError if:
      1. Any patient_id appears in both train and val/test splits.
      2. Any synthetic sample (is_synthetic=True) appears in val or test splits.
      3. Any synthetic sample references source_volume_ids belonging to val/test patients.
      4. Any entry has missing/None label or non-finite label.
      5. Any fully synthetic sample uses a fabricated real patient_id that exists in val/test.
    """
    train_patients = set()
    eval_patients = set()
    eval_source_vols = set()

    for e in entries:
        if e.label is None or not (0.0 <= float(e.label) <= 1.0):
            raise ValueError(f"Invalid label {e.label} for volume {e.volume_id}")

        if e.split in ("val", "test"):
            if e.is_synthetic:
                raise ValueError(
                    f"LEAKAGE: Synthetic volume {e.volume_id} found in {e.split} split!"
                )
            if e.patient_id is not None:
                eval_patients.add(e.patient_id)
            eval_source_vols.add(e.volume_id)
            for sv in e.source_volume_ids:
                eval_source_vols.add(sv)
        elif e.split == "train":
            if e.patient_id is not None and not e.is_synthetic:
                train_patients.add(e.patient_id)
        else:
            raise ValueError(f"Unknown split '{e.split}' for volume {e.volume_id}")

        if val_folds is not None and e.split == "train" and not e.is_synthetic and e.fold in set(val_folds):
            raise ValueError(
                f"LEAKAGE: Train entry {e.volume_id} has fold={e.fold} which is in val_folds={val_folds}"
            )

    overlap = train_patients & eval_patients
    if overlap:
        raise ValueError(f"LEAKAGE: Patients overlap between train and val/test: {sorted(overlap)}")

    # Check synthetic source provenance
    for e in entries:
        if e.is_synthetic:
            if e.patient_id in eval_patients:
                raise ValueError(
                    f"LEAKAGE: Synthetic sample {e.volume_id} references eval patient {e.patient_id}"
                )
            bad_sources = set(e.source_volume_ids) & eval_source_vols
            if bad_sources:
                raise ValueError(
                    f"LEAKAGE: Synthetic sample {e.volume_id} derived from eval volumes {sorted(bad_sources)}"
                )


def build_fold_manifest(
    patient_index_path: Union[str, Path],
    splits_path: Union[str, Path],
    val_folds: Sequence[int],
    data_root: Optional[Path] = None,
) -> List[ManifestEntry]:
    """
    Builds a verified base (A0) manifest for a train/val fold partition from
    Cancer-Mamba's patient_index.json and folds_v1.json.
    """
    with open(patient_index_path, "r", encoding="utf-8") as f:
        patient_index = json.load(f)
    with open(splits_path, "r", encoding="utf-8") as f:
        splits_data = json.load(f)

    patient_to_fold: Dict[str, int] = splits_data["patient_to_fold"]
    val_fold_set = set(val_folds)
    entries: List[ManifestEntry] = []

    for pid in sorted(patient_index.keys()):
        pdata = patient_index[pid]
        label_v2 = pdata.get("label_v2")
        if label_v2 is None:
            continue

        fold = patient_to_fold[pid]
        assert fold == pdata.get("fold"), f"Fold mismatch for {pid}"
        split = "val" if fold in val_fold_set else "train"

        for vol in pdata.get("volumes", []):
            vol_id = f"{vol['study_id']}_{vol['series_id']}"
            rel_path = Path(vol["cached_path"])
            if not rel_path.is_absolute() and data_root is not None:
                resolved = str(data_root / rel_path)
            else:
                resolved = str(rel_path)

            entries.append(
                ManifestEntry(
                    volume_id=vol_id,
                    patient_id=pid,
                    source_volume_ids=[vol_id],
                    fold=fold,
                    split=split,
                    label=float(int(label_v2)),
                    is_synthetic=False,
                    augmentation_method="A0",
                    augmentation_params={},
                    seed=None,
                    generator_checkpoint_id=None,
                    file_path=resolved,
                )
            )

    verify_no_leakage(entries, val_folds=val_folds)
    return entries


def save_manifest(entries: Sequence[ManifestEntry], out_dir: Path, stem: str = "manifest") -> Dict[str, str]:
    """Saves manifest as both JSON and CSV, plus returns its SHA-256 checksum."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [e.to_dict() for e in entries]
    json_path = out_dir / f"{stem}.json"
    csv_path = out_dir / f"{stem}.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)

    return {
        "json_path": str(json_path),
        "csv_path": str(csv_path),
        "checksum": compute_manifest_checksum(entries),
    }

