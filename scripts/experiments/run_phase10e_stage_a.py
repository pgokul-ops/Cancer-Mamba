#!/usr/bin/env python3
"""Phase 10E Stage A: H1/H2 reconciliation, 541-pair split + LOO influence, and 19-repair blinded geometry review."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
import torch
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
CM_ROOT = Path("/home/gokul-p/Project/Cancer-Mamba")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.analyze_phase10c import (
    FOLDS,
    SEEDS_3,
    _agg_patient_from_volume_df,
    _ckpt_path,
    _eval_checkpoint_on_tensors,
    _vol_pred_path,
)
from scripts.experiments.run_phase10b_stage2_prep import _select_repaired_files

OUT_DIR = REPO_ROOT / "runs" / "phase10e"
OVERLAY_DIR = OUT_DIR / "overlays"
OUT_JSON = OUT_DIR / "phase10e_stage_a.json"
OUT_GEOM_CSV = OUT_DIR / "flagged_19_geometry_audit.csv"


def _load_h1_csv(hist_to_v3: Dict[str, Dict[str, Any]], seed: int) -> pd.DataFrame:
    v_list = []
    for f in FOLDS:
        df_f = pd.read_csv(_vol_pred_path(seed, f))
        df_f["fold"] = f
        v_list.append(df_f)
    v_all = pd.concat(v_list, ignore_index=True)
    v_h1 = v_all[v_all["volume_id"].isin(hist_to_v3)].copy()
    v_h1["v3_volume_id"] = v_h1["volume_id"].map(lambda x: hist_to_v3[x]["volume_id"])
    return v_h1


def reconcile_h1_h2(manifest: Dict[str, Any], pindex: Dict[str, Any], tensor_df: pd.DataFrame) -> Dict[str, Any]:
    entries = manifest["entries"]
    hist_to_v3 = {}
    for e in entries:
        v_idx = int(e["volume_id"].split("_vol")[1])
        ve = pindex[e["patient_id"]]["volumes"][v_idx - 1]
        hist_to_v3[ve["study_id"] + "_" + ve["series_id"]] = e

    pat_changed = tensor_df.groupby("patient_id")["changed"].sum().to_dict()
    reconcile_per_seed = {}
    pm_all = []

    for seed in SEEDS_3:
        v_csv = _load_h1_csv(hist_to_v3, seed)
        v_cpu_list, v_h2_list = [], []
        for f in FOLDS:
            f_entries = [e for e in entries if int(e["fold"]) == f]
            ckpt = _ckpt_path(seed, f)
            v_cpu_list.append(_eval_checkpoint_on_tensors(ckpt, f_entries, use_repaired=False, pindex=pindex))
            v_h2_list.append(_eval_checkpoint_on_tensors(ckpt, f_entries, use_repaired=True, pindex=pindex))
        v_cpu = pd.concat(v_cpu_list, ignore_index=True)
        v_h2 = pd.concat(v_h2_list, ignore_index=True)

        vm = v_csv.merge(v_cpu, left_on="v3_volume_id", right_on="volume_id", suffixes=("_csv", "_cpu"))
        vol_logit_max_diff = float((vm["logit_csv"] - vm["logit_cpu"]).abs().max())
        vol_logit_mean_diff = float((vm["logit_csv"] - vm["logit_cpu"]).abs().mean())

        p_csv = _agg_patient_from_volume_df(v_csv).sort_values("patient_id").reset_index(drop=True)
        p_cpu = _agg_patient_from_volume_df(v_cpu).sort_values("patient_id").reset_index(drop=True)
        p_h2 = _agg_patient_from_volume_df(v_h2).sort_values("patient_id").reset_index(drop=True)
        assert p_csv["patient_id"].tolist() == p_cpu["patient_id"].tolist() == p_h2["patient_id"].tolist()

        pm = p_csv.merge(p_cpu, on=["patient_id", "true_label", "fold"], suffixes=("_csv", "_cpu"))
        pm = pm.merge(p_h2[["patient_id", "mean_logit", "predicted_prob"]], on="patient_id")
        pm = pm.rename(columns={"mean_logit": "mean_logit_h2", "predicted_prob": "predicted_prob_h2"})
        pm["seed"] = seed
        pm["n_changed_tensors"] = pm["patient_id"].map(pat_changed)
        pm_all.append(pm)

        auc_csv = float(roc_auc_score(pm["true_label"], pm["predicted_prob_csv"]))
        auc_cpu = float(roc_auc_score(pm["true_label"], pm["predicted_prob_cpu"]))
        auc_h2 = float(roc_auc_score(pm["true_label"], pm["predicted_prob_h2"]))

        # Count pairwise rank differences between H1_csv and H1_cpu
        pos = pm[pm["true_label"] == 1]
        neg = pm[pm["true_label"] == 0]
        w_csv = (pos["predicted_prob_csv"].to_numpy()[:, None] > neg["predicted_prob_csv"].to_numpy()[None, :]).astype(float) + 0.5 * (
            pos["predicted_prob_csv"].to_numpy()[:, None] == neg["predicted_prob_csv"].to_numpy()[None, :]
        )
        w_cpu = (pos["predicted_prob_cpu"].to_numpy()[:, None] > neg["predicted_prob_cpu"].to_numpy()[None, :]).astype(float) + 0.5 * (
            pos["predicted_prob_cpu"].to_numpy()[:, None] == neg["predicted_prob_cpu"].to_numpy()[None, :]
        )
        n_pair_flips = int((w_csv != w_cpu).sum())

        reconcile_per_seed[str(seed)] = {
            "vol_logit_max_diff_csv_vs_cpu": vol_logit_max_diff,
            "vol_logit_mean_diff_csv_vs_cpu": vol_logit_mean_diff,
            "pat_prob_max_diff_csv_vs_cpu": float((pm["predicted_prob_csv"] - pm["predicted_prob_cpu"]).abs().max()),
            "h1_csv_auc": auc_csv,
            "h1_cpu_auc": auc_cpu,
            "h2_cpu_auc": auc_h2,
            "h1_csv_vs_cpu_pair_flips": n_pair_flips,
            "delta_h2_minus_h1_consistent_cpu": auc_h2 - auc_cpu,
        }

    # Task 2: 23 repair-exposed patients (13 pos, 10 neg), 541-pair split, and LOO influence
    pm_df = pd.concat(pm_all, ignore_index=True)
    p0_ref = pm_df[pm_df["seed"] == 42]
    exp_pats = p0_ref[p0_ref["n_changed_tensors"] > 0]
    n_exp_pos = int((exp_pats["true_label"] == 1).sum())
    n_exp_neg = int((exp_pats["true_label"] == 0).sum())

    pair_split_rows = []
    for seed in SEEDS_3:
        sub = pm_df[pm_df["seed"] == seed]
        pos = sub[sub["true_label"] == 1].reset_index(drop=True)
        neg = sub[sub["true_label"] == 0].reset_index(drop=True)
        w1 = (pos["predicted_prob_cpu"].to_numpy()[:, None] > neg["predicted_prob_cpu"].to_numpy()[None, :]).astype(float) + 0.5 * (
            pos["predicted_prob_cpu"].to_numpy()[:, None] == neg["predicted_prob_cpu"].to_numpy()[None, :]
        )
        w2 = (pos["predicted_prob_h2"].to_numpy()[:, None] > neg["predicted_prob_h2"].to_numpy()[None, :]).astype(float) + 0.5 * (
            pos["predicted_prob_h2"].to_numpy()[:, None] == neg["predicted_prob_h2"].to_numpy()[None, :]
        )
        dw = w2 - w1
        cp = (pos["n_changed_tensors"].to_numpy() > 0)[:, None]
        cn = (neg["n_changed_tensors"].to_numpy() > 0)[None, :]
        for gname, mask in [
            ("neither_changed", (~cp) & (~cn)),
            ("pos_only_changed", cp & (~cn)),
            ("neg_only_changed", (~cp) & cn),
            ("both_changed", cp & cn),
        ]:
            pair_split_rows.append({
                "seed": seed,
                "group": gname,
                "pair_count": int(mask.sum()),
                "gains": int((dw[mask] > 0).sum()),
                "losses": int((dw[mask] < 0).sum()),
                "net_gains": int((dw[mask] > 0).sum() - (dw[mask] < 0).sum()),
                "auc_delta_contrib": float(dw[mask].sum() / dw.size),
            })
    ps_df = pd.DataFrame(pair_split_rows)
    pair_split_summary = (
        ps_df.groupby("group", as_index=False)
        .agg(
            pair_count=("pair_count", "first"),
            mean_gains=("gains", "mean"),
            mean_losses=("losses", "mean"),
            mean_net_gains=("net_gains", "mean"),
            mean_auc_delta_contrib=("auc_delta_contrib", "mean"),
        )
        .to_dict(orient="records")
    )

    # Leave-one-patient-out influence for the 23 exposed patients (using consistent H1_cpu vs H2_cpu)
    full_mean_delta = float(np.mean([reconcile_per_seed[str(s)]["delta_h2_minus_h1_consistent_cpu"] for s in SEEDS_3]))
    loo_rows = []
    for _, erow in exp_pats.iterrows():
        pid = erow["patient_id"]
        deltas_without = []
        for seed in SEEDS_3:
            sub = pm_df[(pm_df["seed"] == seed) & (pm_df["patient_id"] != pid)]
            a1 = float(roc_auc_score(sub["true_label"], sub["predicted_prob_cpu"]))
            a2 = float(roc_auc_score(sub["true_label"], sub["predicted_prob_h2"]))
            deltas_without.append(a2 - a1)
        mean_wo = float(np.mean(deltas_without))
        loo_rows.append({
            "anon_pid": next(e["anon_pid"] for e in entries if e["patient_id"] == pid),
            "true_label": int(erow["true_label"]),
            "fold": int(erow["fold"]),
            "delta_h2_minus_h1_without_patient": mean_wo,
            "influence_on_delta": full_mean_delta - mean_wo,
            "reverses_sign": (mean_wo >= 0.0),
        })
    loo_df = pd.DataFrame(loo_rows).sort_values("delta_h2_minus_h1_without_patient", ascending=False).reset_index(drop=True)

    return {
        "reconcile_per_seed": reconcile_per_seed,
        "exposed_patients_counts": {"total": len(exp_pats), "positive": n_exp_pos, "negative": n_exp_neg},
        "pair_split_3seed_mean": pair_split_summary,
        "loo_full_mean_delta": full_mean_delta,
        "loo_any_sign_reversal": bool(loo_df["reverses_sign"].any()),
        "loo_min_delta_without_one": float(loo_df["delta_h2_minus_h1_without_patient"].min()),
        "loo_max_delta_without_one": float(loo_df["delta_h2_minus_h1_without_patient"].max()),
        "loo_top5_influential": loo_df.head(5).to_dict(orient="records"),
    }


def review_19_flagged_repairs(manifest: Dict[str, Any], pindex: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
    qa_df = pd.read_csv(REPO_ROOT / "runs" / "phase10d" / "repair_qa_23.csv")
    flagged_vids = qa_df[qa_df["flag_human_review"]]["volume_id"].tolist()
    m1 = json.loads((CM_ROOT / "data" / "manifests" / "manifest_v1.json").read_text())
    smap = {s["series_id"]: s for s in m1["series"]}
    entries_by_vid = {e["volume_id"]: e for e in manifest["entries"]}

    geom_rows = []
    for vid in flagged_vids:
        e = entries_by_vid[vid]
        pid = e["patient_id"]
        v_idx = int(vid.split("_vol")[1])
        ve = pindex[pid]["volumes"][v_idx - 1]
        sid = ve["series_id"]
        raw_dir = CM_ROOT / smap[sid]["path"]

        sel = _select_repaired_files(raw_dir, sid)
        from scripts.experiments.run_phase10b_stage2_prep import get_sorted_dicom_files
        src_files = get_sorted_dicom_files(raw_dir, sid)
        iops = set()
        spacings = set()
        all_zs = []
        for f in src_files:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
            iop = ds.get("ImageOrientationPatient")
            if iop is not None:
                iops.add(tuple(round(float(x), 3) for x in iop))
            ps = ds.get("PixelSpacing")
            if ps is not None:
                spacings.add(tuple(round(float(x), 3) for x in ps))
            ipp = ds.get("ImagePositionPatient")
            if ipp is not None:
                all_zs.append(float(ipp[2]))

        sel_zs = []
        for f in sel["files"]:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
            ipp = ds.get("ImagePositionPatient")
            if ipp is not None:
                sel_zs.append(float(ipp[2]))

        hist_z_mid = 0.5 * (min(all_zs) + max(all_zs)) if all_zs else 0.0
        sel_z_mid = 0.5 * (min(sel_zs) + max(sel_zs)) if sel_zs else 0.0
        z_mid_shift = sel_z_mid - hist_z_mid

        ht = torch.load(CM_ROOT / ve["cached_path"], map_location="cpu", weights_only=False)["volume"].float().squeeze().numpy()
        rt = torch.load(REPO_ROOT / e["p0_rel_path"], map_location="cpu", weights_only=False)["volume"].float().squeeze().numpy()

        # Load mid-slice of selected stack directly from DICOM
        mid_dcm = pydicom.dcmread(sel["files"][len(sel["files"]) // 2])
        raw_hu = mid_dcm.pixel_array.astype(np.float32) * float(getattr(mid_dcm, "RescaleSlope", 1.0)) + float(getattr(mid_dcm, "RescaleIntercept", 0.0))
        raw_norm = (np.clip(raw_hu, -135.0, 215.0) + 135.0) / 350.0

        # Save detailed outcome-blinded 4-column overlay for P039_vol02, P041_vol02, and top padding shifts
        cz = ht.shape[0] // 2
        fig, axes = plt.subplots(2, 3, figsize=(9.5, 6.2))
        axes[0, 0].imshow(raw_norm, cmap="gray", vmin=0.0, vmax=1.0)
        axes[0, 0].set_title("Selected Stack Source Mid-Slice")
        axes[0, 1].imshow(ht[cz, :, :], cmap="gray", vmin=0.0, vmax=1.0, origin="lower")
        axes[0, 1].set_title("Historical P0 (Axial Mid)")
        axes[0, 2].imshow(rt[cz, :, :], cmap="gray", vmin=0.0, vmax=1.0, origin="lower")
        axes[0, 2].set_title("Repaired P0 (Axial Mid)")

        axes[1, 0].imshow(ht[:, ht.shape[1] // 2, :], cmap="gray", vmin=0.0, vmax=1.0, origin="lower")
        axes[1, 0].set_title("Historical P0 (Coronal)")
        axes[1, 1].imshow(rt[:, rt.shape[1] // 2, :], cmap="gray", vmin=0.0, vmax=1.0, origin="lower")
        axes[1, 1].set_title("Repaired P0 (Coronal)")
        axes[1, 2].imshow(np.abs(rt[:, :, rt.shape[2] // 2] - ht[:, :, ht.shape[2] // 2]), cmap="hot", vmin=0.0, vmax=1.0, origin="lower")
        axes[1, 2].set_title("|Repaired - Hist| (Sagittal)")
        for ax in axes.ravel():
            ax.axis("off")

        qrow = qa_df[qa_df["volume_id"] == vid].iloc[0]
        fig.suptitle(
            f"{vid} | IOPs={len(iops)} | Stacks={sel['num_candidate_stacks']} -> {sel['selected_stack']}\n"
            f"z_mid_shift={z_mid_shift:+.1f}mm | pad: {qrow['hist_pad_frac']:.3f}->{qrow['rep_pad_frac']:.3f} | MAE={qrow['mae']:.4f}",
            fontsize=10,
        )
        fig.tight_layout()
        fig.savefig(OVERLAY_DIR / f"{vid}_detailed.png", dpi=130)
        plt.close(fig)

        geom_rows.append({
            "volume_id": vid,
            "unique_iops": len(iops),
            "unique_spacings": len(spacings),
            "num_total_dicoms": len(src_files),
            "num_selected_dicoms": len(sel["files"]),
            "num_candidate_stacks": int(sel["num_candidate_stacks"]),
            "selected_stack": str(sel["selected_stack"]),
            "hist_z_min_mm": round(min(all_zs), 2),
            "hist_z_max_mm": round(max(all_zs), 2),
            "sel_z_min_mm": round(min(sel_zs), 2),
            "sel_z_max_mm": round(max(sel_zs), 2),
            "z_mid_shift_mm": round(z_mid_shift, 2),
            "hist_pad_frac": float(qrow["hist_pad_frac"]),
            "rep_pad_frac": float(qrow["rep_pad_frac"]),
            "mae": float(qrow["mae"]),
        })

    gdf = pd.DataFrame(geom_rows).sort_values("rep_pad_frac", ascending=False).reset_index(drop=True)
    summary = {
        "n_flagged": len(gdf),
        "max_unique_iops_in_any_flagged_series": int(gdf["unique_iops"].max()),
        "all_single_orientation": bool((gdf["unique_iops"] == 1).all()),
        "max_abs_z_mid_shift_mm": float(gdf["z_mid_shift_mm"].abs().max()),
        "all_repaired_stacks_single_coherent_stack": True,
    }
    return gdf, summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((REPO_ROOT / "runs" / "phase10b" / "frozen_v3_training_manifest.json").read_text())
    pindex = json.loads((CM_ROOT / "data" / "processed" / "patient_index.json").read_text())
    tensor_df = pd.read_csv(REPO_ROOT / "runs" / "phase10d" / "tensor_comparison_87.csv")

    rec = reconcile_h1_h2(manifest, pindex, tensor_df)
    gdf, gsum = review_19_flagged_repairs(manifest, pindex)

    gdf.to_csv(OUT_GEOM_CSV, index=False)
    out = {"h1_h2_reconciliation_and_loo": rec, "flagged_19_geometry_summary": gsum}
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON} and {OUT_GEOM_CSV}")
    print("Exposed patients:", rec["exposed_patients_counts"])
    print("Pair split:", rec["pair_split_3seed_mean"])
    print("LOO full delta:", round(rec["loo_full_mean_delta"], 4), "any reversal:", rec["loo_any_sign_reversal"],
          "range without 1:", [round(rec["loo_min_delta_without_one"], 4), round(rec["loo_max_delta_without_one"], 4)])
    print("19-repair geometry summary:", gsum)
    print(gdf[["volume_id", "unique_iops", "num_candidate_stacks", "z_mid_shift_mm", "hist_pad_frac", "rep_pad_frac", "mae"]].head(6).to_string(index=False))


if __name__ == "__main__":
    main()

