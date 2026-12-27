#!/usr/bin/env python3
"""Export predesignated G0 Full100 2x VAE interpolation dataset locally with provenance & checksums."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import CLASSES

EXPORT_DIR = REPO_ROOT / "runs" / "v2_export_g0"
V2_FULL_DIR = REPO_ROOT / "runs" / "v2_full"


def _save_png(arr_u8: torch.Tensor, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr_u8.squeeze().numpy(), mode="L").save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    g0_dir = V2_FULL_DIR / "full100_ext" / "G0"
    qa = json.loads((g0_dir / "full100_a3_qa.json").read_text())
    if not (qa["finite"] and qa["exact_dup_frac"] == 0.0 and qa["nn_cos_max"] < 0.999):
        raise RuntimeError(f"G0 quality checks failed: {qa}")

    manifest = json.loads((REPO_ROOT / "data" / "splits" / "manifest_us_v2.json").read_text())
    tensor_dict = torch.load(REPO_ROOT / "data" / "processed" / "images_224_u8.pt", map_location="cpu", weights_only=False)
    syn_obj = torch.load(g0_dir / "full100_a3_x2.pt", map_location="cpu", weights_only=False)

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "data" / "splits" / "manifest_us_v2.json", EXPORT_DIR / "manifest_us_v2.json")
    if (g0_dir / "vae_full100_ckpt.pt").exists():
        shutil.copy2(g0_dir / "vae_full100_ckpt.pt", EXPORT_DIR / "vae_full100_g0_ckpt.pt")

    checksum_lines = []
    # Export real_train, real_val, real_test
    for e in manifest["entries"]:
        sp_dir = f"real_{e['split']}"
        rel = Path(sp_dir) / e["class_name"] / f"{e['image_id']}.png"
        sha = _save_png(tensor_dict[e["image_id"]], EXPORT_DIR / rel)
        checksum_lines.append(f"{sha}  {rel}")

    # Export synthetic_train + provenance
    prov_rows = []
    syn_imgs = syn_obj["images_u8"]
    for i, prow in enumerate(syn_obj["provenance"]):
        cls_name = prow["class_name"]
        rel = Path("synthetic_train") / cls_name / f"syn_g0_{i:04d}.png"
        sha = _save_png(syn_imgs[i], EXPORT_DIR / rel)
        checksum_lines.append(f"{sha}  {rel}")
        prov_rows.append({**prow, "rel_path": str(rel), "sha256": sha, "gen_seed": 6000})

    pd.DataFrame(prov_rows).to_csv(EXPORT_DIR / "provenance.csv", index=False)
    (EXPORT_DIR / "checksums.sha256").write_text("\n".join(checksum_lines) + "\n")
    (EXPORT_DIR / "export_metadata.json").write_text(json.dumps({
        "ready_for_reuse": True,
        "manifest_v2_sha256": manifest["manifest_sha256"],
        "generator_rep": "G0",
        "qa": qa,
    }, indent=2))

    # Write standalone dataset_loader.py
    loader_code = '''"""Reusable loader for OV-Augment-US v2 G0 exported dataset."""
from __future__ import annotations
from pathlib import Path
from typing import Tuple
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

CLASSES = ["complex_cyst", "dominant_follicle", "healthy", "poly_cyst", "simple_cyst"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

class OVUSExportDataset(Dataset):
    def __init__(self, root: str | Path, split: str = "train", include_synthetic: bool = False) -> None:
        self.root = Path(root)
        self.samples = []
        real_dir = self.root / f"real_{split}"
        for c in CLASSES:
            for p in sorted((real_dir / c).glob("*.png")):
                self.samples.append((p, CLASS_TO_IDX[c], False))
        if split == "train" and include_synthetic:
            syn_dir = self.root / "synthetic_train"
            for c in CLASSES:
                for p in sorted((syn_dir / c).glob("*.png")):
                    self.samples.append((p, CLASS_TO_IDX[c], True))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, bool]:
        p, y, is_syn = self.samples[idx]
        arr = np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0), y, is_syn
'''
    (EXPORT_DIR / "dataset_loader.py").write_text(loader_code)
    print(f"Exported G0 dataset to {EXPORT_DIR} ({len(prov_rows)} synthetic + {len(manifest['entries'])} real images).")


if __name__ == "__main__":
    main()

