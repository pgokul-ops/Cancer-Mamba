#!/usr/bin/env python3
"""Deduplicate, cluster derived families, freeze 70/15/15 + 25%-train splits, and cache 224x224 tensors."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import CLASSES, CLASS_TO_IDX, preprocess_ultrasound_2d


def _canonical_dhash(gray_arr: np.ndarray) -> int:
    cands = []
    for k in range(4):
        rk = np.rot90(gray_arr, k)
        for arr in (rk, np.fliplr(rk)):
            sm = np.asarray(Image.fromarray(arr).resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
            bits = (sm[:, 1:] > sm[:, :-1]).ravel()
            val = 0
            for b in bits:
                val = (val << 1) | int(b)
            cands.append(val)
    return min(cands)


def _assign_stratified_group_splits(
    families: List[Dict[str, Any]],
    seed: int = 2026,
) -> Dict[str, str]:
    """Deterministically assign each derived family to train (70%), val (15%), or test (15%)."""
    rng = np.random.default_rng(seed)
    fam_to_split: Dict[str, str] = {}

    for cls in CLASSES:
        cls_fams = [f for f in families if f["class_name"] == cls]
        # Sort by size descending then family_id, with deterministic tie-breaking shuffle within size buckets
        rng.shuffle(cls_fams)
        cls_fams.sort(key=lambda x: -x["size"])

        total_imgs = sum(f["size"] for f in cls_fams)
        targets = {"train": 0.70 * total_imgs, "val": 0.15 * total_imgs, "test": 0.15 * total_imgs}
        counts = {"train": 0, "val": 0, "test": 0}

        for f in cls_fams:
            # Assign to split with largest relative deficit (target - current) / target
            best_split = max(
                ("train", "val", "test"),
                key=lambda sp: ((targets[sp] - counts[sp]) / max(1.0, targets[sp]), sp == "train"),
            )
            fam_to_split[f["family_id"]] = best_split
            counts[best_split] += f["size"]

    return fam_to_split


def _select_train_25pct_subset(
    train_families: List[Dict[str, Any]],
    seed: int = 2026,
) -> set[str]:
    """Select a stratified, group-preserving 25% subset of TRAIN families."""
    rng = np.random.default_rng(seed + 1)
    selected: set[str] = set()
    for cls in CLASSES:
        cls_fams = [f for f in train_families if f["class_name"] == cls]
        rng.shuffle(cls_fams)
        cls_fams.sort(key=lambda x: -x["size"])
        target_imgs = 0.25 * sum(f["size"] for f in cls_fams)
        cur = 0
        for f in cls_fams:
            if cur + f["size"] <= target_imgs + 0.5 * f["size"] or cur == 0:
                selected.add(f["family_id"])
                cur += f["size"]
                if cur >= target_imgs:
                    break
    return selected


def main() -> None:
    raw_root = REPO_ROOT / "data" / "raw" / "Ovarian_US"
    proc_dir = REPO_ROOT / "data" / "processed"
    splits_dir = REPO_ROOT / "data" / "splits"
    proc_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    # 1. Deduplicate exact-byte copies and compute canonical dhash
    uniq_by_sha: Dict[str, Dict[str, Any]] = {}
    total_raw_jpgs = 0
    for cls in CLASSES:
        for f in sorted((raw_root / cls).glob("*.jpg")):
            total_raw_jpgs += 1
            b_sha = hashlib.sha256(f.read_bytes()).hexdigest()
            if b_sha not in uniq_by_sha:
                with Image.open(f) as im:
                    im.load()
                    g_arr = np.asarray(im.convert("L"))
                    ch = _canonical_dhash(g_arr)
                    ten_u8 = (preprocess_ultrasound_2d(im, target_size=224).squeeze(0) * 255.0).round().to(torch.uint8)
                uniq_by_sha[b_sha] = {
                    "byte_sha256": b_sha,
                    "class_name": cls,
                    "label": CLASS_TO_IDX[cls],
                    "rep_filename": f.name,
                    "rel_path": str(f.relative_to(REPO_ROOT)),
                    "canon_dhash": ch,
                    "tensor_u8": ten_u8,
                    "dup_count": 1,
                }
            else:
                assert uniq_by_sha[b_sha]["class_name"] == cls, f"Cross-class exact dup: {f}"
                uniq_by_sha[b_sha]["dup_count"] += 1

    # 2. Cluster into derived families within each class (Hamming <= 6 on canonical dhash)
    entries: List[Dict[str, Any]] = []
    families: List[Dict[str, Any]] = []
    tensor_dict: Dict[str, torch.Tensor] = {}

    for cls in CLASSES:
        cls_items = sorted([v for v in uniq_by_sha.values() if v["class_name"] == cls], key=lambda x: x["rep_filename"])
        ch_vals = sorted({x["canon_dhash"] for x in cls_items})
        parent = list(range(len(ch_vals)))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(len(ch_vals)):
            for j in range(i + 1, len(ch_vals)):
                if (ch_vals[i] ^ ch_vals[j]).bit_count() <= 6:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[rj] = ri

        ch_to_root = {ch_vals[i]: find(i) for i in range(len(ch_vals))}
        root_to_fam_idx: Dict[int, str] = {}
        fam_members: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        for idx_item, item in enumerate(cls_items):
            r = ch_to_root[item["canon_dhash"]]
            if r not in root_to_fam_idx:
                fam_id = f"{cls}_fam_{len(root_to_fam_idx):04d}"
                root_to_fam_idx[r] = fam_id
            fid = root_to_fam_idx[r]
            img_id = f"{cls}_{idx_item:04d}"
            tensor_dict[img_id] = item["tensor_u8"]
            rec = {
                "image_id": img_id,
                "family_id": fid,
                "class_name": cls,
                "label": item["label"],
                "byte_sha256": item["byte_sha256"],
                "rep_filename": item["rep_filename"],
                "raw_dup_count": item["dup_count"],
            }
            entries.append(rec)
            fam_members[fid].append(rec)

        for fid, mems in fam_members.items():
            families.append({"family_id": fid, "class_name": cls, "label": CLASS_TO_IDX[cls], "size": len(mems)})

    # 3. Assign splits & 25% limited-data subset
    fam_to_split = _assign_stratified_group_splits(families, seed=2026)
    train_fams = [f for f in families if fam_to_split[f["family_id"]] == "train"]
    train_25_fams = _select_train_25pct_subset(train_fams, seed=2026)

    for e in entries:
        e["split"] = fam_to_split[e["family_id"]]
        e["in_train_25pct"] = (e["family_id"] in train_25_fams)

    # Save cached uint8 tensors and manifest
    torch.save(tensor_dict, proc_dir / "images_224_u8.pt")

    summary: Dict[str, Any] = {
        "total_raw_jpgs": total_raw_jpgs,
        "unique_byte_images": len(entries),
        "derived_families": len(families),
        "split_counts": dict(Counter(e["split"] for e in entries)),
        "train_25pct_count": sum(1 for e in entries if e["in_train_25pct"]),
        "class_by_split": {
            sp: dict(Counter(e["class_name"] for e in entries if e["split"] == sp))
            for sp in ("train", "val", "test")
        },
        "class_in_train_25pct": dict(Counter(e["class_name"] for e in entries if e["in_train_25pct"])),
    }

    manifest_obj = {
        "dataset": "ucimachinelearning/ovarian-ultrasound-image-dataset",
        "benchmark_note": "Exploratory image-level (derived-family-grouped) benchmark; patient IDs unavailable.",
        "classes": CLASSES,
        "summary": summary,
        "entries": entries,
    }
    m_bytes = json.dumps(manifest_obj, indent=2).encode()
    manifest_obj["manifest_sha256"] = hashlib.sha256(m_bytes).hexdigest()
    (splits_dir / "manifest_us_v1.json").write_text(json.dumps(manifest_obj, indent=2))
    print(json.dumps(summary, indent=2))
    print("manifest_sha256:", manifest_obj["manifest_sha256"])


if __name__ == "__main__":
    main()

