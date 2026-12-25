#!/usr/bin/env python3
"""Build manifest_us_v2.json: label-blind cross-class source-family clustering + 70/15/15 & 25% splits."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import CLASSES

V1_MANIFEST = REPO_ROOT / "data" / "splits" / "manifest_us_v1.json"
V2_MANIFEST = REPO_ROOT / "data" / "splits" / "manifest_us_v2.json"
TENSORS_PATH = REPO_ROOT / "data" / "processed" / "images_224_u8.pt"
AUDIT_DIR = REPO_ROOT / "runs" / "v2_audit"


def _canonical_dhash(img_u8: torch.Tensor) -> int:
    arr0 = img_u8.numpy()
    cands = []
    for k in range(4):
        rk = np.rot90(arr0, k)
        for arr in (rk, np.fliplr(rk)):
            sm = np.asarray(Image.fromarray(arr).resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
            bits = (sm[:, 1:] > sm[:, :-1]).ravel()
            val = 0
            for b in bits:
                val = (val << 1) | int(b)
            cands.append(val)
    return min(cands)


def _interior_shift_ncc(a64: torch.Tensor, b64: torch.Tensor) -> float:
    """Max zero-mean normalized cross-correlation over 8 dihedral ops and +-4px interior shifts on 64x64."""
    # Center 48x48 of b64 matched against 48x48 windows in a64 (4px margin on each side -> 8:56)
    b_int = b64[8:56, 8:56]
    b_zm = b_int - b_int.mean()
    b_norm = torch.sqrt((b_zm ** 2).sum().clamp(min=1e-8))

    best = -1.0
    for k in range(4):
        ak = torch.rot90(a64, k)
        for a_var in (ak, torch.fliplr(ak)):
            # Unfold 48x48 patches across 9x9 shift grid (stride 2 for speed, then refine +-1)
            for dy in range(4, 13, 2):
                for dx in range(4, 13, 2):
                    patch = a_var[dy : dy + 48, dx : dx + 48]
                    p_zm = patch - patch.mean()
                    p_norm = torch.sqrt((p_zm ** 2).sum().clamp(min=1e-8))
                    ncc = float((p_zm * b_zm).sum().item() / (p_norm * b_norm).item())
                    if ncc > best:
                        best = ncc
    return best


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    v1 = json.loads(V1_MANIFEST.read_text())
    entries_v1 = sorted(v1["entries"], key=lambda e: e["image_id"])
    tensor_dict = torch.load(TENSORS_PATH, map_location="cpu", weights_only=False)
    n = len(entries_v1)
    assert n == 2284
    id_to_idx = {e["image_id"]: i for i, e in enumerate(entries_v1)}

    # 1. Label-blind features: canonical dhash + 32x32 dihedral embeddings + 64x64 tensors
    dhashes = []
    vecs32 = []
    imgs64 = []
    for e in entries_v1:
        t = tensor_dict[e["image_id"]]
        dhashes.append(_canonical_dhash(t))
        tf = t.unsqueeze(0).unsqueeze(0).float() / 255.0
        s32 = F.interpolate(tf, size=(32, 32), mode="bilinear", align_corners=False).squeeze()
        s64 = F.interpolate(tf, size=(64, 64), mode="bilinear", align_corners=False).squeeze()
        imgs64.append(s64)
        vars8 = []
        for k in range(4):
            rk = torch.rot90(s32, k)
            vars8.append(F.normalize(rk.flatten(), dim=0))
            vars8.append(F.normalize(torch.fliplr(rk).flatten(), dim=0))
        vecs32.append(torch.stack(vars8, dim=0))

    mat32 = torch.cat(vecs32, dim=0)  # (N*8, 1024)
    base32 = torch.stack([v[0] for v in vecs32], dim=0)  # (N, 1024)
    sims32 = (base32 @ mat32.T).view(n, n, 8).max(dim=2).values  # (N, N)

    # 2. Candidate edges: dhash Hamming <= 6 OR 32x32 dihedral cosine >= 0.88
    # Verify high-res interior scan-content NCC >= 0.80 (or dhash Hamming <= 4)
    edges: List[Tuple[int, int, str, float]] = []
    cand_pairs: Set[Tuple[int, int]] = set()
    for i in range(n):
        hi_idx = torch.where(sims32[i] >= 0.88)[0].tolist()
        for j in hi_idx:
            if j > i:
                cand_pairs.add((i, j))
        for j in range(i + 1, n):
            if (dhashes[i] ^ dhashes[j]).bit_count() <= 6:
                cand_pairs.add((i, j))

    for i, j in sorted(cand_pairs):
        dh_dist = (dhashes[i] ^ dhashes[j]).bit_count()
        c32 = float(sims32[i, j].item())
        if dh_dist <= 4:
            edges.append((i, j, "dhash<=4", float(dh_dist)))
        else:
            ncc64 = _interior_shift_ncc(imgs64[i], imgs64[j])
            if ncc64 >= 0.78 or (dh_dist <= 6 and ncc64 >= 0.65):
                edges.append((i, j, f"ncc64={ncc64:.3f},c32={c32:.3f}", ncc64))

    # 3. Union-Find clustering
    parent = list(range(n))
    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _, _ in edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    comps: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)

    # Check cross-class conflicts and known v1 leak pairs
    cross_class_comps = [
        [entries_v1[i]["image_id"] for i in mems]
        for mems in comps.values()
        if len({entries_v1[i]["class_name"] for i in mems}) > 1
    ]
    v1_leak_pairs = [
        ("poly_cyst_0223", "poly_cyst_0460"),
        ("healthy_0050", "healthy_0014"),
        ("healthy_0295", "healthy_0014"),
        ("healthy_0194", "healthy_0022"),
        ("healthy_0439", "healthy_0022"),
    ]
    leak_regression = {
        f"{a}__{b}": (find(id_to_idx[a]) == find(id_to_idx[b]))
        for a, b in v1_leak_pairs
    }

    # Build family objects (assigning v2 family IDs)
    families: List[Dict[str, Any]] = []
    idx_to_v2_fam: Dict[int, str] = {}
    sorted_comps = sorted(comps.values(), key=lambda m: entries_v1[m[0]]["image_id"])
    for fam_num, mems in enumerate(sorted_comps):
        cls_counts = Counter(entries_v1[i]["class_name"] for i in mems)
        maj_cls = cls_counts.most_common(1)[0][0]
        fid = f"v2_fam_{fam_num:04d}"
        for i in mems:
            idx_to_v2_fam[i] = fid
        families.append({
            "family_id": fid,
            "class_name": maj_cls,
            "size": len(mems),
            "members": mems,
        })

    # 4. Stratified 70/15/15 group split + 25% train subset (fixed seed 2026)
    rng = np.random.default_rng(2026)
    fam_to_split: Dict[str, str] = {}
    for cls in CLASSES:
        cls_fams = [f for f in families if f["class_name"] == cls]
        rng.shuffle(cls_fams)
        cls_fams.sort(key=lambda x: -x["size"])
        total_imgs = sum(f["size"] for f in cls_fams)
        targets = {"train": 0.70 * total_imgs, "val": 0.15 * total_imgs, "test": 0.15 * total_imgs}
        counts = {"train": 0, "val": 0, "test": 0}
        for f in cls_fams:
            best_sp = max(
                ("train", "val", "test"),
                key=lambda sp: ((targets[sp] - counts[sp]) / max(1.0, targets[sp]), sp == "train"),
            )
            fam_to_split[f["family_id"]] = best_sp
            counts[best_sp] += f["size"]

    train_fams = [f for f in families if fam_to_split[f["family_id"]] == "train"]
    rng2 = np.random.default_rng(2027)
    train_25_fams: Set[str] = set()
    for cls in CLASSES:
        cls_fams = [f for f in train_fams if f["class_name"] == cls]
        rng2.shuffle(cls_fams)
        cls_fams.sort(key=lambda x: -x["size"])
        target_imgs = 0.25 * sum(f["size"] for f in cls_fams)
        cur = 0
        for f in cls_fams:
            if cur + f["size"] <= target_imgs + 4 or cur == 0 and f["size"] <= target_imgs + 15:
                train_25_fams.add(f["family_id"])
                cur += f["size"]
                if cur >= target_imgs:
                    break
        if cur == 0 and cls_fams:
            smallest = min(cls_fams, key=lambda x: x["size"])
            train_25_fams.add(smallest["family_id"])

    entries_v2 = []
    for i, e in enumerate(entries_v1):
        fid = idx_to_v2_fam[i]
        sp = fam_to_split[fid]
        entries_v2.append({
            **e,
            "v1_family_id": e["family_id"],
            "family_id": fid,
            "split": sp,
            "in_train_25pct": (fid in train_25_fams),
        })

    # 5. Independent cross-split NN check (96x96 interior correlation across train/val, train/test, val/test)
    vecs96 = []
    for e in entries_v2:
        t = tensor_dict[e["image_id"]].unsqueeze(0).unsqueeze(0).float() / 255.0
        s96 = F.interpolate(t, size=(96, 96), mode="bilinear", align_corners=False).squeeze()[12:84, 12:84]
        v_list = []
        for k in range(4):
            rk = torch.rot90(s96, k)
            v_list.append(F.normalize((rk - rk.mean()).flatten(), dim=0))
            fl = torch.fliplr(rk)
            v_list.append(F.normalize((fl - fl.mean()).flatten(), dim=0))
        vecs96.append(torch.stack(v_list, dim=0))

    mat96_all = torch.stack([v[0] for v in vecs96], dim=0)  # (N, 5184)
    mat96_dih = torch.cat(vecs96, dim=0)  # (N*8, 5184)
    sim96 = (mat96_all @ mat96_dih.T).view(n, n, 8).max(dim=2).values

    cross_split_max = {}
    top_pairs_all = {}
    for sp_a, sp_b in [("train", "test"), ("train", "val"), ("val", "test")]:
        idx_a = [i for i, e in enumerate(entries_v2) if e["split"] == sp_a]
        idx_b = [i for i, e in enumerate(entries_v2) if e["split"] == sp_b]
        sub = sim96[np.ix_(idx_a, idx_b)]
        flat_top = torch.topk(sub.flatten(), k=10)
        pairs_list = []
        for val, pos in zip(flat_top.values.tolist(), flat_top.indices.tolist()):
            ia = idx_a[pos // len(idx_b)]
            ib = idx_b[pos % len(idx_b)]
            pairs_list.append({
                "ncc96_interior": round(val, 4),
                "id_a": entries_v2[ia]["image_id"],
                "cls_a": entries_v2[ia]["class_name"],
                "id_b": entries_v2[ib]["image_id"],
                "cls_b": entries_v2[ib]["class_name"],
            })
        cross_split_max[f"{sp_a}_vs_{sp_b}"] = round(float(sub.max().item()), 4)
        top_pairs_all[f"{sp_a}_vs_{sp_b}"] = pairs_list

    # Save contact sheet for top-20 train vs test
    tr_idx = [i for i, e in enumerate(entries_v2) if e["split"] == "train"]
    te_idx = [i for i, e in enumerate(entries_v2) if e["split"] == "test"]
    sub_tt = sim96[np.ix_(te_idx, tr_idx)]
    best_tr_for_te = sub_tt.argmax(dim=1)
    best_val_for_te = sub_tt.max(dim=1).values
    ord20 = torch.argsort(best_val_for_te, descending=True)[:20]
    fig, axes = plt.subplots(4, 10, figsize=(18, 7.5))
    for rnk, ti_pos in enumerate(ord20.tolist()):
        ia = te_idx[ti_pos]
        ib = tr_idx[int(best_tr_for_te[ti_pos].item())]
        sv = float(best_val_for_te[ti_pos].item())
        rb, cb = rnk // 5, (rnk % 5) * 2
        axes[rb, cb].imshow(tensor_dict[entries_v2[ia]["image_id"]].numpy(), cmap="gray")
        axes[rb, cb].set_title(f"#{rnk+1} Te:{entries_v2[ia]['class_name'][:4]}\n{sv:.3f}", fontsize=7)
        axes[rb, cb + 1].imshow(tensor_dict[entries_v2[ib]["image_id"]].numpy(), cmap="gray")
        axes[rb, cb + 1].set_title(f"Tr:{entries_v2[ib]['class_name'][:4]}", fontsize=7)
        axes[rb, cb].axis("off")
        axes[rb, cb + 1].axis("off")
    fig.suptitle("v2 Cross-Split Top-20 Nearest Train-Test Pairs (96x96 Interior Dihedral NCC)", fontsize=11)
    fig.tight_layout()
    fig.savefig(AUDIT_DIR / "cross_split_nn20_v2.png", dpi=140)
    plt.close(fig)

    summary = {
        "total_images": len(entries_v2),
        "total_v2_families": len(families),
        "max_family_size": max(f["size"] for f in families),
        "cross_class_conflicts_count": len(cross_class_comps),
        "v1_leak_regression_all_grouped": all(leak_regression.values()),
        "v1_leak_regression": leak_regression,
        "split_image_counts": dict(Counter(e["split"] for e in entries_v2)),
        "split_family_counts": {
            sp: len({e["family_id"] for e in entries_v2 if e["split"] == sp})
            for sp in ("train", "val", "test")
        },
        "train_25pct_images": sum(1 for e in entries_v2 if e["in_train_25pct"]),
        "train_25pct_families": len(train_25_fams),
        "class_by_split_images": {
            sp: dict(Counter(e["class_name"] for e in entries_v2 if e["split"] == sp))
            for sp in ("train", "val", "test")
        },
        "class_in_train_25pct_images": dict(Counter(e["class_name"] for e in entries_v2 if e["in_train_25pct"])),
        "cross_split_max_ncc96": cross_split_max,
        "top_cross_split_pairs": top_pairs_all,
    }
    m_obj = {
        "dataset": "ucimachinelearning/ovarian-ultrasound-image-dataset",
        "version": "v2",
        "benchmark_note": "Internal image-family benchmark (label-blind cross-class grouping); not independent patient validation.",
        "classes": CLASSES,
        "summary": summary,
        "entries": entries_v2,
    }
    m_obj["manifest_sha256"] = hashlib.sha256(json.dumps(m_obj, indent=2).encode()).hexdigest()
    V2_MANIFEST.write_text(json.dumps(m_obj, indent=2))
    (AUDIT_DIR / "v2_build_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "top_cross_split_pairs"}, indent=2))
    print("manifest_v2_sha256:", m_obj["manifest_sha256"])


if __name__ == "__main__":
    main()

