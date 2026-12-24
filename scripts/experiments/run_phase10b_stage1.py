#!/usr/bin/env python3
"""Phase 10B Stage 1: Study/series reconciliation, slice-normal geometry, frozen selection manifest, and Fold-0 overlap."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pydicom

REPO_ROOT = Path(__file__).resolve().parents[2]
CM_ROOT = Path("/home/gokul-p/Project/Cancer-Mamba")
for p in (str(REPO_ROOT), str(CM_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from preprocessing.dicom import get_sorted_dicom_files


def analyze_slice_normal_geometry(file_names: List[str], series_id: str) -> Dict[str, Any]:
    """Compute slice positions along DICOM slice normal (IPP . (r x c)) and detect gaps/duplicates."""
    positions = []
    normal = None
    first_ds = None
    for f in file_names:
        ds = pydicom.dcmread(f, stop_before_pixels=True)
        if first_ds is None:
            first_ds = ds
        ipp = ds.get("ImagePositionPatient", None)
        iop = ds.get("ImageOrientationPatient", None)
        if normal is None and iop is not None and len(iop) == 6:
            r = np.array(iop[:3], dtype=float)
            c = np.array(iop[3:], dtype=float)
            cross = np.cross(r, c)
            nlen = np.linalg.norm(cross)
            if nlen > 1e-6:
                normal = cross / nlen
        if ipp is not None and normal is not None:
            positions.append(float(np.dot(np.array(ipp, dtype=float), normal)))

    if len(positions) < 2:
        return {
            "n_slices": len(file_names),
            "dz_median_mm": None, "dz_min_mm": None, "dz_max_mm": None,
            "num_dups": 0, "num_gaps": 0, "irregular_geometry": True,
            "ds0": first_ds,
        }

    pos_sorted = np.sort(np.array(positions, dtype=float))
    diffs = np.diff(pos_sorted)
    med_dz = float(np.median(diffs))
    min_dz = float(np.min(diffs))
    max_dz = float(np.max(diffs))
    num_dups = int(np.sum(diffs < 0.01))
    num_gaps = int(np.sum(diffs > 1.5 * max(0.1, med_dz)))
    irregular = (num_dups > 0) or (num_gaps > 0) or (med_dz > 0 and max_dz / med_dz > 1.5)
    return {
        "n_slices": len(file_names),
        "z_span_mm": round(float(pos_sorted[-1] - pos_sorted[0]), 2),
        "dz_median_mm": round(med_dz, 3),
        "dz_min_mm": round(min_dz, 3),
        "dz_max_mm": round(max_dz, 3),
        "num_dups": num_dups,
        "num_gaps": num_gaps,
        "irregular_geometry": bool(irregular),
        "ds0": first_ds,
    }


def main() -> None:
    out_dir = REPO_ROOT / "runs" / "phase10b"
    out_dir.mkdir(parents=True, exist_ok=True)

    pindex = json.loads((CM_ROOT / "data/processed/patient_index.json").read_text())
    manifest = json.loads((CM_ROOT / "data/manifests/manifest_v1.json").read_text())
    meta_df = pd.read_csv(CM_ROOT / "DATA/metadata.csv")
    meta_by_series = meta_df.set_index("Series UID").to_dict(orient="index")
    smap = {s["series_id"]: s for s in manifest["series"]}

    elig_pids = sorted([pid for pid, info in pindex.items() if info.get("label_v2") is not None])
    anon_map = {pid: f"P{i+1:03d}" for i, pid in enumerate(elig_pids)}

    # 1. Reconcile all 159 series with DICOM headers & slice-normal geometry
    all_rows = []
    for pid in elig_pids:
        pinfo = pindex[pid]
        anon_pid = anon_map[pid]
        tss = pid.split("-")[1]

        # Collect per-study chronological keys
        study_dates_map: Dict[str, tuple] = {}
        vol_infos = []
        for v_idx, v in enumerate(pinfo["volumes"]):
            sid = v["series_id"]
            st_id = v["study_id"]
            s_entry = smap.get(sid, {})
            m_entry = meta_by_series.get(sid, {})
            raw_dir = CM_ROOT / s_entry["path"]
            files = get_sorted_dicom_files(raw_dir, sid)
            geom = analyze_slice_normal_geometry(files, sid)
            ds0 = geom.pop("ds0")

            sdate = str(m_entry.get("Study Date", ds0.get("StudyDate", "")) if ds0 else "").strip()
            stime = str(ds0.get("StudyTime", "") if ds0 else "").strip()
            if st_id not in study_dates_map:
                study_dates_map[st_id] = (sdate, stime, st_id)
            vol_infos.append((v_idx, v, s_entry, m_entry, geom, ds0, sdate))

        # Rank studies chronologically within patient
        ordered_studies = sorted(study_dates_map.keys(), key=lambda k: study_dates_map[k])
        study_rank_map = {k: idx + 1 for idx, k in enumerate(ordered_studies)}

        for v_idx, v, s_entry, m_entry, geom, ds0, sdate in vol_infos:
            st_rank = study_rank_map[v["study_id"]]
            if len(ordered_studies) == 1:
                timing_status = "earliest_available_unverified"
                timing_evidence = "single_study_on_disk; no_clinical_tx_dates"
            elif st_rank == 1:
                timing_status = "earliest_available_unverified"
                timing_evidence = f"earliest_of_{len(ordered_studies)}_studies; no_clinical_tx_dates"
            else:
                timing_status = "later_visit_suspected_followup_or_postop"
                timing_evidence = f"study_rank_{st_rank}_of_{len(ordered_studies)}"

            conv_kernel = str(ds0.get("ConvolutionKernel", "")) if ds0 else ""
            acq_num = str(ds0.get("AcquisitionNumber", "")) if ds0 else ""
            for_uid = str(ds0.get("FrameOfReferenceUID", "")) if ds0 else ""
            body_part = str(ds0.get("BodyPartExamined", "")) if ds0 else ""
            series_num = str(ds0.get("SeriesNumber", "")) if ds0 else ""

            all_rows.append({
                "anon_pid": anon_pid,
                "pid": pid,
                "tss_site": tss,
                "fold": int(pinfo["fold"]),
                "label_v2": int(pinfo["label_v2"]),
                "vol_idx": v_idx + 1,
                "study_id": v["study_id"],
                "series_id": v["series_id"],
                "study_rank": st_rank,
                "n_patient_studies": len(ordered_studies),
                "timing_status": timing_status,
                "timing_evidence": timing_evidence,
                "role_tag": v.get("role_tag", ""),
                "series_desc": v.get("series_description", ""),
                "study_desc": str(m_entry.get("Study Description", "")),
                "body_part": body_part,
                "convolution_kernel": conv_kernel,
                "acq_num": acq_num,
                "for_uid": for_uid,
                "series_num": series_num,
                "manufacturer": str(s_entry.get("manufacturer", "UNKNOWN")),
                "overlay_rel_path": f"../phase10a/overlays/{anon_pid}/vol_{v_idx+1:02d}.png",
                **geom,
            })

    df = pd.DataFrame(all_rows)

    # 2. Frozen selection rules (outcome-blinded, applied BEFORE viewing outcomes/predictions)
    # Rule A: Retain only qualifying earliest study (study_rank == 1)
    # Rule B: Exclude chest_std and lung_window
    # Rule C: Within same patient + study_rank == 1 + same (for_uid, acq_num, z_span_mm, n_slices),
    #         avoid counting duplicate reconstructions; keep primary_routine or first soft-tissue series.
    df["included"] = False
    df["exclusion_reason"] = ""

    # First pass: Rule A & Rule B
    for idx, row in df.iterrows():
        if row["study_rank"] > 1:
            df.at[idx, "exclusion_reason"] = "later_visit_study"
        elif row["role_tag"] in ("chest_std", "lung_window"):
            df.at[idx, "exclusion_reason"] = f"excluded_role_{row['role_tag']}"
        else:
            df.at[idx, "included"] = True

    # Second pass: Rule C (duplicate reconstructions within same qualifying study)
    for pid, grp in df[df["included"]].groupby("pid"):
        if len(grp) <= 1:
            continue
        seen_acq = {}
        # Prefer primary_routine > contrast_enhanced_general > portal_venous > delayed > non_contrast, then more slices
        prio = {"primary_routine": 0, "contrast_enhanced_general": 1, "portal_venous": 2, "delayed": 3, "non_contrast": 4}
        grp_sorted = grp.assign(_p=grp["role_tag"].map(lambda x: prio.get(x, 5))).sort_values(["_p", "n_slices"], ascending=[True, False])
        for idx, row in grp_sorted.iterrows():
            key = (row["for_uid"], row["acq_num"], row["z_span_mm"], row["n_slices"])
            if row["for_uid"] and row["acq_num"] and key in seen_acq:
                df.at[idx, "included"] = False
                df.at[idx, "exclusion_reason"] = "duplicate_reconstruction_same_acq"
            else:
                seen_acq[key] = idx

    # Save de-identified selection manifest (no outcomes in blinded review queue; manifest records eligibility)
    sel_cols = [
        "anon_pid", "tss_site", "fold", "vol_idx", "study_rank", "n_patient_studies",
        "timing_status", "timing_evidence", "role_tag", "series_desc", "body_part",
        "manufacturer", "n_slices", "z_span_mm", "dz_median_mm", "dz_max_mm",
        "num_dups", "num_gaps", "irregular_geometry", "included", "exclusion_reason",
    ]
    df[sel_cols].to_csv(out_dir / "selection_manifest_v1.csv", index=False)

    # Review queue: all 18 chest/lung, all later-visit studies, all irregular_geometry
    rq = df[(df["role_tag"].isin(["chest_std", "lung_window"])) | (df["study_rank"] > 1) | (df["irregular_geometry"])]
    rq[sel_cols + ["overlay_rel_path"]].to_csv(out_dir / "review_queue.csv", index=False)

    # Patient-level retention counts (0, 1, >1)
    pat_ret = df.groupby("pid").agg(
        anon_pid=("anon_pid", "first"),
        fold=("fold", "first"),
        label_v2=("label_v2", "first"),
        n_orig_vols=("vol_idx", "count"),
        n_kept=("included", "sum"),
        has_chest_or_lung=("role_tag", lambda s: any(x in ("chest_std", "lung_window") for x in s)),
        n_studies=("n_patient_studies", "first"),
        has_irregular=("irregular_geometry", "any"),
        tss_site=("tss_site", "first"),
    ).reset_index()

    ret_dist = Counter(pat_ret["n_kept"])
    lost_patients = int((pat_ret["n_kept"] == 0).sum())
    kept_pat = pat_ret[pat_ret["n_kept"] > 0]
    fold_class_counts = {
        f: {
            "n_patients": int(len(kept_pat[kept_pat["fold"] == f])),
            "n_pos": int(kept_pat[kept_pat["fold"] == f]["label_v2"].sum()),
            "n_neg": int((kept_pat[kept_pat["fold"] == f]["label_v2"] == 0).sum()),
            "n_vols": int(kept_pat[kept_pat["fold"] == f]["n_kept"].sum()),
        }
        for f in range(5)
    }

    # 4. Descriptive overlap with Phase 9 persistently misranked patients
    stab_dir = REPO_ROOT / "runs" / "phase9" / "stability_20seed"
    pat_probs_20 = defaultdict(list)
    for pfile in sorted(stab_dir.glob("s*_f*.json")):
        rec = json.loads(pfile.read_text())
        for row in rec["budgets"]["480"]["val_patient_table"]:
            pat_probs_20[row["patient_id"]].append(row["predicted_prob"])

    pat_ret["mean_prob_20seeds"] = pat_ret["pid"].map(lambda p: float(np.mean(pat_probs_20[p])))
    pat_ret["misranked_20s"] = pat_ret.apply(
        lambda r: (r["label_v2"] == 1 and r["mean_prob_20seeds"] < 0.45) or (r["label_v2"] == 0 and r["mean_prob_20seeds"] > 0.65),
        axis=1,
    )

    overlap_by_fold = []
    for f in range(5):
        sub = pat_ret[pat_ret["fold"] == f]
        mis = sub[sub["misranked_20s"]]
        overlap_by_fold.append({
            "fold": f,
            "n_patients": int(len(sub)),
            "n_misranked": int(len(mis)),
            "misranked_with_chest_or_lung": int(mis["has_chest_or_lung"].sum()),
            "misranked_multi_study": int((mis["n_studies"] > 1).sum()),
            "misranked_irregular_geom": int(mis["has_irregular"].sum()),
            "misranked_tss30": int((mis["tss_site"] == "30").sum()),
            "misranked_kept0": int((mis["n_kept"] == 0).sum()),
        })

    summary = {
        "total_series_audited": len(df),
        "included_series": int(df["included"].sum()),
        "excluded_series": int((~df["included"]).sum()),
        "exclusion_reasons": dict(Counter(df.loc[~df["included"], "exclusion_reason"])),
        "timing_status_counts": dict(Counter(df["timing_status"])),
        "irregular_geometry_series": int(df["irregular_geometry"].sum()),
        "review_queue_count": len(rq),
        "patient_retention_counts_0_1_gt1": {str(k): int(v) for k, v in sorted(ret_dist.items())},
        "patients_lost_all_series": lost_patients,
        "proposed_cohort_patients": int(len(kept_pat)),
        "proposed_cohort_class_counts": {"pos": int(kept_pat["label_v2"].sum()), "neg": int((kept_pat["label_v2"] == 0).sum())},
        "proposed_cohort_fold_counts": fold_class_counts,
        "misranked_overlap_by_fold": overlap_by_fold,
    }
    (out_dir / "phase10b_stage1_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

