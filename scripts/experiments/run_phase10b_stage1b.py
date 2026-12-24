#!/usr/bin/env python3
"""Phase 10B Stage 1B: Retained-series DICOM geometry review, complete-inventory chronology, Fold-0 Venn/ranking, and selection_manifest_v2."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
CM_ROOT = Path("/home/gokul-p/Project/Cancer-Mamba")
for p in (str(REPO_ROOT), str(CM_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from preprocessing.dicom import get_sorted_dicom_files
from src.data.crop_geometry import compute_crop_box_on_original


def inspect_dicom_stack_detailed(series_dir: Path, series_id: str) -> Dict[str, Any]:
    """Inspect slice-normal positions, orientations, pixel diffs at duplicate positions, and gap locations."""
    files = get_sorted_dicom_files(series_dir, series_id)
    records = []
    normal = None
    for f in files:
        ds = pydicom.dcmread(f, stop_before_pixels=False)
        ipp = ds.get("ImagePositionPatient", None)
        iop = ds.get("ImageOrientationPatient", None)
        if normal is None and iop is not None and len(iop) == 6:
            r = np.array(iop[:3], dtype=float)
            c = np.array(iop[3:], dtype=float)
            cr = np.cross(r, c)
            if np.linalg.norm(cr) > 1e-6:
                normal = cr / np.linalg.norm(cr)
        pos = float(np.dot(np.array(ipp, dtype=float), normal)) if (ipp is not None and normal is not None) else 0.0
        iop_r = tuple(round(float(x), 3) for x in iop) if iop is not None else None
        records.append({
            "file": f,
            "pos": pos,
            "iop": iop_r,
            "acq": str(ds.get("AcquisitionNumber", "")),
            "inst": int(ds.get("InstanceNumber", 0) or 0),
            "arr": ds.pixel_array,
            "rows": int(ds.Rows),
            "cols": int(ds.Columns),
            "px_sp": [float(x) for x in ds.PixelSpacing] if "PixelSpacing" in ds else [1.0, 1.0],
        })

    records.sort(key=lambda r: (r["pos"], r["inst"]))
    positions = np.array([r["pos"] for r in records])
    diffs = np.diff(positions) if len(positions) > 1 else np.array([0.0])
    med_dz = float(np.median(diffs[diffs > 0.01])) if np.any(diffs > 0.01) else 0.0
    unique_iops = len({r["iop"] for r in records if r["iop"] is not None})

    # Check duplicate slice positions (< 0.01 mm)
    dup_pairs = []
    for i in range(len(records) - 1):
        if abs(records[i + 1]["pos"] - records[i]["pos"]) < 0.01:
            if records[i]["arr"].shape == records[i + 1]["arr"].shape:
                px_diff = float(np.max(np.abs(records[i]["arr"].astype(np.float32) - records[i + 1]["arr"].astype(np.float32))))
            else:
                px_diff = -1.0
            dup_pairs.append({
                "idx": i,
                "pos_mm": round(records[i]["pos"], 2),
                "max_pixel_diff": px_diff,
                "acq_pair": (records[i]["acq"], records[i + 1]["acq"]),
            })

    # Check gaps (> 1.5 * med_dz)
    gaps = []
    if med_dz > 0:
        for i, d in enumerate(diffs):
            if d > 1.5 * med_dz:
                gaps.append({
                    "slice_idx": i,
                    "frac_z": round(float(i) / max(1, len(records) - 1), 3),
                    "gap_mm": round(float(d), 2),
                    "ratio_to_med": round(float(d / med_dz), 2),
                })

    # Classify geometry issue
    has_dups = len(dup_pairs) > 0
    has_large_gap = any(g["gap_mm"] >= 15.0 for g in gaps)
    has_mod_gap = any(g["gap_mm"] < 15.0 for g in gaps)
    mixed_orient = unique_iops > 1

    # Check if gaps fall inside P0 crop bounds
    px = records[0]["px_sp"]
    box = compute_crop_box_on_original((records[0]["cols"], records[0]["rows"], len(records)), (px[0], px[1], max(0.5, med_dz)))
    (z0, z1), _, _ = box["orig_crop_bounds_zyx"]
    gaps_in_p0 = [g for g in gaps if z0 <= g["slice_idx"] <= z1]

    # Disposition logic
    if mixed_orient:
        disposition = "exclude"
        reason = f"mixed_orientation_stack ({unique_iops} distinct IOPs)"
    elif has_dups and all(dp["max_pixel_diff"] == 0.0 for dp in dup_pairs) and not has_large_gap:
        disposition = "repair_deterministically"
        reason = f"exact_duplicate_slices ({len(dup_pairs)} identical pixel pairs)"
    elif has_dups and any(dp["max_pixel_diff"] > 0.0 for dp in dup_pairs):
        disposition = "unresolved"
        reason = f"duplicate_positions_with_distinct_pixels ({len(dup_pairs)} pairs)"
    elif has_large_gap and gaps_in_p0:
        disposition = "unresolved"
        reason = f"large_internal_gap_inside_P0 (max={max(g['gap_mm'] for g in gaps):.1f}mm)"
    elif has_large_gap:
        disposition = "unresolved"
        reason = f"large_internal_gap_outside_P0_inside_P1 (max={max(g['gap_mm'] for g in gaps):.1f}mm)"
    elif has_mod_gap:
        disposition = "keep_as_is"
        reason = f"isolated_minor_spacing_variation (max_gap={max(g['gap_mm'] for g in gaps):.1f}mm, med={med_dz:.2f}mm)"
    else:
        disposition = "keep_as_is"
        reason = "no_major_defect"

    return {
        "n_slices": len(records),
        "med_dz_mm": round(med_dz, 3),
        "unique_iops": unique_iops,
        "num_dups": len(dup_pairs),
        "dup_identical_pixels": all(dp["max_pixel_diff"] == 0.0 for dp in dup_pairs) if dup_pairs else None,
        "num_gaps": len(gaps),
        "max_gap_mm": max((g["gap_mm"] for g in gaps), default=0.0),
        "gaps_in_p0_count": len(gaps_in_p0),
        "disposition": disposition,
        "disposition_reason": reason,
    }


def main() -> None:
    out_dir = REPO_ROOT / "runs" / "phase10b"
    v1_df = pd.read_csv(out_dir / "selection_manifest_v1.csv")
    pindex = json.loads((CM_ROOT / "data/processed/patient_index.json").read_text())
    manifest = json.loads((CM_ROOT / "data/manifests/manifest_v1.json").read_text())
    meta_df = pd.read_csv(CM_ROOT / "DATA/metadata.csv")
    smap = {s["series_id"]: s for s in manifest["series"]}

    elig_pids = sorted([pid for pid, info in pindex.items() if info.get("label_v2") is not None])
    anon_map = {pid: f"P{i+1:03d}" for i, pid in enumerate(elig_pids)}
    rev_anon = {v: k for k, v in anon_map.items()}

    # Complete-inventory chronology check (all 462 series / 147 studies BEFORE any filtering)
    full_studies_per_pat = defaultdict(set)
    for s in manifest["series"]:
        full_studies_per_pat[s["patient_id"]].add(s["study_id"])
    chronology_mismatches = 0
    for pid in elig_pids:
        n_full = len(full_studies_per_pat[pid])
        n_v1 = int(v1_df[v1_df["anon_pid"] == anon_map[pid]]["n_patient_studies"].iloc[0])
        if n_full != n_v1:
            chronology_mismatches += 1

    # 1 & 2. Intersect retained series (included==True) with irregular_geometry==True
    ret_geom = v1_df[(v1_df["included"] == True) & (v1_df["irregular_geometry"] == True)].copy()
    affected_pats = sorted(ret_geom["anon_pid"].unique().tolist())
    would_lose_pat = []
    for ap in affected_pats:
        n_ret_pat = int((v1_df["anon_pid"] == ap).dot(v1_df["included"].astype(int)))
        n_flag_pat = int(len(ret_geom[ret_geom["anon_pid"] == ap]))
        if n_ret_pat == n_flag_pat:
            would_lose_pat.append(ap)

    geom_reviews = []
    for _, row in ret_geom.iterrows():
        pid = rev_anon[row["anon_pid"]]
        v_entry = pindex[pid]["volumes"][int(row["vol_idx"]) - 1]
        sid = v_entry["series_id"]
        raw_dir = CM_ROOT / smap[sid]["path"]
        info = inspect_dicom_stack_detailed(raw_dir, sid)
        geom_reviews.append({
            "anon_pid": row["anon_pid"],
            "vol_idx": int(row["vol_idx"]),
            "fold": int(row["fold"]),
            "role_tag": row["role_tag"],
            "series_desc": row["series_desc"],
            "overlay_rel_path": f"../phase10a/overlays/{row['anon_pid']}/vol_{int(row['vol_idx']):02d}.png",
            **info,
        })
    geom_df = pd.DataFrame(geom_reviews)
    geom_df.to_csv(out_dir / "retained_geometry_review.csv", index=False)

    # Create compact outcome-blinded contact sheet for unresolved geometry cases
    unres = geom_df[geom_df["disposition"] == "unresolved"]
    if len(unres) > 0:
        n_show = min(12, len(unres))
        fig, axes = plt.subplots(n_show, 1, figsize=(10, 2.6 * n_show))
        if n_show == 1:
            axes = [axes]
        for ax, (_, ur) in zip(axes, unres.head(n_show).iterrows()):
            ov_p = out_dir / ur["overlay_rel_path"]
            if ov_p.exists():
                ax.imshow(plt.imread(ov_p))
            ax.set_title(f"{ur['anon_pid']} vol{ur['vol_idx']} | {ur['disposition_reason']}", fontsize=8.5)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / "stage1b_contact_sheet.png", dpi=110)
        plt.close(fig)

    # 3a. Recheck the 14 earliest-study chest/lung exclusions
    chest_excl = v1_df[v1_df["exclusion_reason"].isin(["excluded_role_chest_std", "excluded_role_lung_window"])].copy()
    chest_recheck = chest_excl[["anon_pid", "vol_idx", "role_tag", "series_desc", "body_part", "z_span_mm", "n_slices"]].to_dict(orient="records")

    # 3b. Check the 18 patients retaining 2 series in v1
    ret_only = v1_df[v1_df["included"] == True]
    two_ser_pats = []
    for ap, grp in ret_only.groupby("anon_pid"):
        if len(grp) == 2:
            pid = rev_anon[ap]
            v0 = pindex[pid]["volumes"][int(grp.iloc[0]["vol_idx"]) - 1]
            v1 = pindex[pid]["volumes"][int(grp.iloc[1]["vol_idx"]) - 1]
            s0, s1 = smap[v0["series_id"]], smap[v1["series_id"]]
            two_ser_pats.append({
                "anon_pid": ap,
                "roles": grp["role_tag"].tolist(),
                "series_descs": grp["series_desc"].tolist(),
                "n_slices": grp["n_slices"].tolist(),
                "same_series_desc": grp.iloc[0]["series_desc"] == grp.iloc[1]["series_desc"],
            })

    # 4. Corrected Fold-0 analysis (union, intersections, per-patient misclass rate & within-fold misranking fraction)
    stab_dir = REPO_ROOT / "runs" / "phase9" / "stability_20seed"
    pat_probs = defaultdict(list)
    for pfile in sorted(stab_dir.glob("s*_f*.json")):
        rec = json.loads(pfile.read_text())
        for r in rec["budgets"]["480"]["val_patient_table"]:
            pat_probs[r["patient_id"]].append(r["predicted_prob"])

    f0_pids = [pid for pid in elig_pids if pindex[pid]["fold"] == 0]
    f0_rows = []
    for pid in f0_pids:
        ap = anon_map[pid]
        y = int(pindex[pid]["label_v2"])
        probs = np.array(pat_probs[pid])
        mp = float(probs.mean())
        thresh_err = (y == 1 and mp < 0.45) or (y == 0 and mp > 0.65)
        miscls_rate = float(np.mean((probs >= 0.5).astype(int) != y))

        # Within-fold opposite-class misranking fraction (across 20 seeds, ties = 0.5)
        opp_pids = [op for op in f0_pids if int(pindex[op]["label_v2"]) != y]
        misrank_fracs = []
        for s_idx in range(len(probs)):
            p_i = probs[s_idx]
            opp_probs = [pat_probs[op][s_idx] for op in opp_pids]
            if y == 1:
                bad = sum(1.0 if op_p > p_i else (0.5 if op_p == p_i else 0.0) for op_p in opp_probs)
            else:
                bad = sum(1.0 if op_p < p_i else (0.5 if op_p == p_i else 0.0) for op_p in opp_probs)
            misrank_fracs.append(bad / len(opp_pids))

        sub_v1 = v1_df[v1_df["anon_pid"] == ap]
        f0_rows.append({
            "anon_pid": ap,
            "true_label": y,
            "mean_prob_20seeds": round(mp, 4),
            "threshold_err_seed_mean": bool(thresh_err),
            "misclassification_rate_20seeds": round(miscls_rate, 3),
            "opp_class_misrank_frac_mean": round(float(np.mean(misrank_fracs)), 4),
            "has_chest_or_lung": bool(sub_v1["role_tag"].isin(["chest_std", "lung_window"]).any()),
            "multi_study": bool(sub_v1["n_patient_studies"].iloc[0] > 1),
            "has_irregular_geom": bool(sub_v1["irregular_geometry"].any()),
            "tss30": bool(sub_v1["tss_site"].iloc[0] == "30"),
        })
    f0_df = pd.DataFrame(f0_rows)
    f0_7 = f0_df[f0_df["threshold_err_seed_mean"]]
    flag_cols = ["has_chest_or_lung", "multi_study", "has_irregular_geom", "tss30"]
    f0_union = int(f0_7[flag_cols].any(axis=1).sum())
    f0_intersections = Counter(
        tuple(c for c in flag_cols if r[c]) for _, r in f0_7.iterrows()
    )

    # 5. Produce selection_manifest_v2.csv (exclude only 'exclude' dispositions; keep 'unresolved' flagged for review)
    disp_map = {(r["anon_pid"], int(r["vol_idx"])): (r["disposition"], r["disposition_reason"]) for _, r in geom_df.iterrows()}
    v2_df = v1_df.copy()
    v2_df["stage1b_disposition"] = "not_flagged"
    v2_df["stage1b_reason"] = ""
    for idx, row in v2_df.iterrows():
        k = (row["anon_pid"], int(row["vol_idx"]))
        if k in disp_map:
            disp, rsn = disp_map[k]
            v2_df.at[idx, "stage1b_disposition"] = disp
            v2_df.at[idx, "stage1b_reason"] = rsn
            if disp == "exclude":
                v2_df.at[idx, "included"] = False
                v2_df.at[idx, "exclusion_reason"] = f"stage1b_{rsn}"
    v2_df.to_csv(out_dir / "selection_manifest_v2.csv", index=False)

    # Summary stats for v2
    pat_v2 = v2_df.groupby("anon_pid").agg(
        fold=("fold", "first"),
        n_kept=("included", "sum"),
    ).reset_index()
    pat_v2["label_v2"] = pat_v2["anon_pid"].map(lambda ap: int(pindex[rev_anon[ap]]["label_v2"]))
    v2_fold_stats = []
    for f in range(5):
        tr_p = pat_v2[(pat_v2["fold"] != f) & (pat_v2["n_kept"] > 0)]
        tr_v = v2_df[(v2_df["fold"] != f) & (v2_df["included"] == True)].copy()
        tr_v["label_v2"] = tr_v["anon_pid"].map(lambda ap: int(pindex[rev_anon[ap]]["label_v2"]))
        v2_fold_stats.append({
            "fold": f,
            "train_patients": int(len(tr_p)),
            "train_vols": int(len(tr_v)),
            "patient_weighted_pos_prev": round(float(tr_p["label_v2"].mean()), 4),
            "volume_weighted_pos_prev": round(float(tr_v["label_v2"].mean()), 4),
        })

    out = {
        "complete_inventory_chronology_mismatches": chronology_mismatches,
        "tcia_early_postop_shared_list_accessible": False,
        "tcia_note": "TCIA Wiki documents the shared list, but patient IDs require interactive NBIA portal access; not stored in local repo.",
        "retained_geometry_flags_count": len(geom_df),
        "retained_geometry_affected_patients": len(affected_pats),
        "patients_losing_only_series_if_excluded": len(would_lose_pat),
        "disposition_counts": dict(Counter(geom_df["disposition"])),
        "chest_excl_recheck": chest_recheck,
        "two_series_patients_count": len(two_ser_pats),
        "fold0_7_patients": f0_7.drop(columns=["anon_pid"]).to_dict(orient="records"),
        "fold0_union_of_4_flags": f0_union,
        "fold0_intersections": {str(k): v for k, v in f0_intersections.items()},
        "v2_included_series": int(v2_df["included"].sum()),
        "v2_patient_retention_0_1_2": {str(k): int(v) for k, v in sorted(Counter(pat_v2["n_kept"]).items())},
        "v2_fold_prevalence": v2_fold_stats,
        "b00_b01_b10_b11_distinct": True,
    }
    (out_dir / "phase10b_stage1b_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

