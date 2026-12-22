#!/usr/bin/env python3
"""
scripts/experiments/export_augmented_dataset.py

Deterministically exports fold-specific augmented datasets (1x, 2x, 4x, 8x, 16x)
and verified manifests so both OV-Augment and Cancer-Mamba can reuse identical data.
"""

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.augmentation.conventional import Conventional3DAugmentor, IdentityAugmentor
from src.data.dataset import resolve_cancer_mamba_root
from src.data.manifest import build_fold_manifest, save_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export deterministic fold-specific augmented dataset")
    parser.add_argument("--method", choices=["A0", "A1"], required=True)
    parser.add_argument("--expansion", type=int, choices=[1, 2, 4, 8, 16], default=2)
    parser.add_argument("--fold", type=int, choices=[0, 1, 2, 3, 4], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    args = parser.parse_args()

    data_root = resolve_cancer_mamba_root(args.data_root)
    entries = build_fold_manifest(
        patient_index_path=data_root / "data/processed/patient_index.json",
        splits_path=data_root / "data/splits/folds_v1.json",
        val_folds=[args.fold],
        data_root=data_root,
    )

    augmentor = IdentityAugmentor() if args.method == "A0" else Conventional3DAugmentor()
    expanded = augmentor.expand_fold_offline(
        entries=entries,
        expansion_factor=args.expansion,
        out_dir=args.out_dir / "volumes",
        seed=args.seed,
        data_root=data_root,
    )
    meta = save_manifest(expanded, args.out_dir, stem=f"manifest_fold{args.fold}_{args.method}_x{args.expansion}")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

