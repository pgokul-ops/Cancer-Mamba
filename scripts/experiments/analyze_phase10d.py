#!/usr/bin/env python3
"""Phase 10D: B00 checkpoint inventory, 87-tensor P0 audit, H1-vs-H2 ranking attribution, and 23-repair overlays."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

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

OUT_DIR = REPO_ROOT / "runs" / "phase10d"
OVERLAY_DIR = OUT_DIR / "overlays"
OUT_JSON = OUT_DIR / "phase10d_analysis.json"
OUT_TENSOR_CSV = OUT_DIR / "tensor_comparison_87.csv"
OUT_REPAIR_CSV = OUT_DIR / "repair_qa_23.csv"


def _tensor_sha256(t: torch.Tensor) -> str:
    arr = np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def inventory_b00_checkpoints() -> Dict[str, Any]:
    available = []
    missing = []
    for seed in SEEDS_3:
        for fold in FOLDS:
            p_ckpt = REPO_ROOT / "runs" / "phase10b_matrix" / "B00" / f"s{seed}_f{fold}_480.pt"
            p_tmp = REPO_ROOT / "runs" / "phase10b_matrix" / "tmp_ckpts" / f"B00_s{seed}_f{fold}.pt"
            if p_ckpt.exists() or p_tmp.exists():
                available.append((seed, fold))
            else:
                missing.append((seed, fold))
    return {
        "seeds_checked": SEEDS_3,
        "folds_checked": FOLDS,
        "available_count": len(available),
        "missing_count": len(missing),
        "j0_identifiable_without_retraining": False,
        "minimum_runs_required_to_recover_j0": (
            "15 trajectories (B00 for seeds [42, 100, 200] x 5 folds at 480 steps saving "
            "480-step checkpoint_last.pt), followed by frozen eval on 87 historical P0 tensors (not launched)."
        ),
    }


def audit_87_tensors(manifest: Dict[str, Any], pindex: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    repaired_set = {f"{r['anon_pid']}_vol{int(r['vol_idx']):02d}" for r in manifest["repaired_23"]}
    rows = []
    for e in manifest["entries"]:
        vid = e["volume_id"]
        pid = e["patient_id"]
        v_idx = int(vid.split("_vol")[1])
        ve = pindex[pid]["volumes"][v_idx - 1]
        hist_path = CM_ROOT / ve["cached_path"]
        rep_path = REPO_ROOT / e["p0_rel_path"]

        ht = torch.load(hist_path, map_location="cpu", weights_only=False)["volume"].float()
        rt = torch.load(rep_path, map_location="cpu", weights_only=False)["volume"].float()
        diff = (rt - ht).abs()
        max_abs = float(diff.max().item())
        mae = float(diff.mean().item())
        h_sha = _tensor_sha256(ht)
        r_sha = _tensor_sha256(rt)
        changed = (h_sha != r_sha)

        rows.append({
            "volume_id": vid,
            "anon_pid": e["anon_pid"],
            "patient_id": pid,
            "fold": int(e["fold"]),
            "stage1c_status": e["stage1c_status"],
            "in_repaired_23": (vid in repaired_set),
            "hist_sha256": h_sha,
            "rep_sha256": r_sha,
            "changed": changed,
            "max_abs_diff": max_abs,
            "mae": mae,
            "hist_zero_frac": float((ht == 0.0).float().mean().item()),
            "rep_zero_frac": float((rt == 0.0).float().mean().item()),
            "hist_mean": float(ht.mean().item()),
            "rep_mean": float(rt.mean().item()),
        })

    df = pd.DataFrame(rows)
    changed_vids = set(df[df["changed"]]["volume_id"].tolist())
    unexplained = sorted(changed_vids - repaired_set)
    missing_from_changed = sorted(repaired_set - changed_vids)

    pat_changed_counts = df.groupby("patient_id")["changed"].sum().to_dict()
    n_0 = sum(1 for v in pat_changed_counts.values() if v == 0)
    n_1 = sum(1 for v in pat_changed_counts.values() if v == 1)
    n_2 = sum(1 for v in pat_changed_counts.values() if v == 2)

    summary = {
        "total_series": len(df),
        "changed_count": int(df["changed"].sum()),
        "unchanged_count": int((~df["changed"]).sum()),
        "repaired_23_count": len(repaired_set),
        "unexplained_changes_outside_repaired_23": unexplained,
        "repaired_23_with_zero_change": missing_from_changed,
        "unchanged_max_abs_diff": float(df[~df["changed"]]["max_abs_diff"].max()),
        "changed_max_abs_diff_min": float(df[df["changed"]]["max_abs_diff"].min()),
        "changed_max_abs_diff_max": float(df[df["changed"]]["max_abs_diff"].max()),
        "changed_mae_min": float(df[df["changed"]]["mae"].min()),
        "changed_mae_max": float(df[df["changed"]]["mae"].max()),
        "patients_by_changed_tensor_count": {"0_changed": n_0, "1_changed": n_1, "2_changed": n_2},
    }
    return df, summary


def analyze_h1_vs_h2_ranking(
    manifest: Dict[str, Any],
    pindex: Dict[str, Any],
    tensor_df: pd.DataFrame,
) -> Dict[str, Any]:
    pat_changed = tensor_df.groupby("patient_id")["changed"].sum().to_dict()
    changed_vids = set(tensor_df[tensor_df["changed"]]["volume_id"].tolist())
    entries = manifest["entries"]

    per_seed_summary = {}
    pair_group_records: Dict[str, List[Dict[str, Any]]] = {"all": [], "within": [], "cross": []}
    pat_prob_shifts: List[pd.DataFrame] = []
    max_unchanged_cpu_logit_diff = 0.0

    for seed in SEEDS_3:
        v_h1_list = []
        v_h2_list = []
        for f in FOLDS:
            f_entries = [e for e in entries if int(e["fold"]) == f]
            ckpt = _ckpt_path(seed, f)
            v_h1_list.append(_eval_checkpoint_on_tensors(ckpt, f_entries, use_repaired=False, pindex=pindex))
            v_h2_list.append(_eval_checkpoint_on_tensors(ckpt, f_entries, use_repaired=True, pindex=pindex))

        v_h1 = pd.concat(v_h1_list, ignore_index=True)
        v_h2 = pd.concat(v_h2_list, ignore_index=True)
        merged_v = v_h1.merge(v_h2, on=["patient_id", "volume_id", "true_label", "fold"], suffixes=("_h1", "_h2"))
        unch_diff = float((merged_v[~merged_v["volume_id"].isin(changed_vids)]["logit_h1"] - merged_v[~merged_v["volume_id"].isin(changed_vids)]["logit_h2"]).abs().max())
        max_unchanged_cpu_logit_diff = max(max_unchanged_cpu_logit_diff, unch_diff)

        p_h1 = _agg_patient_from_volume_df(v_h1).sort_values("patient_id").reset_index(drop=True)
        p_h2 = _agg_patient_from_volume_df(v_h2).sort_values("patient_id").reset_index(drop=True)
        assert p_h1["patient_id"].tolist() == p_h2["patient_id"].tolist()

        pm = p_h1.merge(p_h2, on=["patient_id", "true_label", "fold"], suffixes=("_h1", "_h2"))
        pm["seed"] = seed
        pm["n_changed_tensors"] = pm["patient_id"].map(pat_changed)
        pm["prob_diff_h2_minus_h1"] = pm["predicted_prob_h2"] - pm["predicted_prob_h1"]
        pat_prob_shifts.append(pm)

        # Pairwise analysis: 45 pos x 27 neg = 1,215 pairs
        pos = pm[pm["true_label"] == 1].reset_index(drop=True)
        neg = pm[pm["true_label"] == 0].reset_index(drop=True)

        p1_pos, p1_neg = pos["predicted_prob_h1"].to_numpy()[:, None], neg["predicted_prob_h1"].to_numpy()[None, :]
        p2_pos, p2_neg = pos["predicted_prob_h2"].to_numpy()[:, None], neg["predicted_prob_h2"].to_numpy()[None, :]
        w1 = (p1_pos > p1_neg).astype(np.float64) + 0.5 * (p1_pos == p1_neg).astype(np.float64)
        w2 = (p2_pos > p2_neg).astype(np.float64) + 0.5 * (p2_pos == p2_neg).astype(np.float64)
        dw = w2 - w1

        f_same = (pos["fold"].to_numpy()[:, None] == neg["fold"].to_numpy()[None, :])
        c_pos = (pos["n_changed_tensors"].to_numpy() > 0)[:, None]
        c_neg = (neg["n_changed_tensors"].to_numpy() > 0)[None, :]

        groups = {
            "neither_changed": (~c_pos) & (~c_neg),
            "one_changed": (c_pos ^ c_neg),
            "both_changed": (c_pos & c_neg),
        }

        seed_dict: Dict[str, Any] = {
            "h1_cpu_auc": float(w1.mean()),
            "h2_cpu_auc": float(w2.mean()),
            "delta_auc": float(dw.mean()),
        }
        for scope, smask in [("all", np.ones_like(f_same, dtype=bool)), ("within", f_same), ("cross", ~f_same)]:
            denom = int(smask.sum())
            for gname, gmask in groups.items():
                m = smask & gmask
                cnt = int(m.sum())
                gains = int((dw[m] > 0).sum())
                losses = int((dw[m] < 0).sum())
                ties_unch = int((dw[m] == 0).sum())
                contrib = float(dw[m].sum() / denom)
                pair_group_records[scope].append({
                    "seed": seed,
                    "group": gname,
                    "pair_count": cnt,
                    "gains": gains,
                    "losses": losses,
                    "unchanged": ties_unch,
                    "auc_delta_contrib": contrib,
                })
                if scope == "all":
                    seed_dict[gname] = {"pair_count": cnt, "gains": gains, "losses": losses, "contrib": contrib}
        per_seed_summary[str(seed)] = seed_dict

    # Aggregate across 3 seeds
    agg_groups = {}
    for scope in ("all", "within", "cross"):
        df_s = pd.DataFrame(pair_group_records[scope])
        agg_groups[scope] = {}
        for gname in ("neither_changed", "one_changed", "both_changed"):
            sub = df_s[df_s["group"] == gname]
            agg_groups[scope][gname] = {
                "pair_count": int(sub["pair_count"].iloc[0]),
                "mean_gains": float(sub["gains"].mean()),
                "mean_losses": float(sub["losses"].mean()),
                "mean_unchanged": float(sub["unchanged"].mean()),
                "mean_auc_delta_contrib": float(sub["auc_delta_contrib"].mean()),
            }

    # Patient-level concentration of H2 - H1 probability shifts
    all_pm = pd.concat(pat_prob_shifts, ignore_index=True)
    pat_summary = (
        all_pm.groupby(["patient_id", "true_label", "fold", "n_changed_tensors"], as_index=False)["prob_diff_h2_minus_h1"]
        .agg(mean_diff="mean", abs_mean_diff=lambda x: float(np.abs(np.mean(x))))
        .sort_values("abs_mean_diff", ascending=False)
    )
    changed_pats = pat_summary[pat_summary["n_changed_tensors"] > 0]
    top5_changed = changed_pats.head(5)[["fold", "n_changed_tensors", "mean_diff"]].to_dict(orient="records")

    return {
        "max_unchanged_cpu_logit_diff": max_unchanged_cpu_logit_diff,
        "per_seed": per_seed_summary,
        "pair_group_3seed_mean": agg_groups,
        "n_patients_with_changed_tensors": int((pat_summary["n_changed_tensors"] > 0).sum()),
        "n_patients_with_nonzero_prob_shift": int((pat_summary["abs_mean_diff"] > 1e-9).sum()),
        "top5_patient_prob_shifts_anonymized": top5_changed,
    }


def make_23_repair_overlays(manifest: Dict[str, Any], pindex: Dict[str, Any]) -> pd.DataFrame:
    OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
    v3_df = pd.read_csv(REPO_ROOT / "runs" / "phase10b" / "selection_manifest_v3.csv")
    v3_map = {(r["anon_pid"], int(r["vol_idx"])): r for _, r in v3_df.iterrows()}
    rep_meta = {(r["anon_pid"], int(r["vol_idx"])): r for r in manifest["repaired_23"]}

    qa_rows = []
    for e in manifest["entries"]:
        vid = e["volume_id"]
        ap = e["anon_pid"]
        v_idx = int(vid.split("_vol")[1])
        if (ap, v_idx) not in rep_meta:
            continue

        ve = pindex[e["patient_id"]]["volumes"][v_idx - 1]
        ht = torch.load(CM_ROOT / ve["cached_path"], map_location="cpu", weights_only=False)["volume"].float().squeeze().numpy()
        rt = torch.load(REPO_ROOT / e["p0_rel_path"], map_location="cpu", weights_only=False)["volume"].float().squeeze().numpy()
        diff = np.abs(rt - ht)

        # Mid-slices (Z, Y, X)
        cz, cy, cx = ht.shape[0] // 2, ht.shape[1] // 2, ht.shape[2] // 2
        fig, axes = plt.subplots(3, 3, figsize=(9, 8.5))
        titles = ["Historical P0", "Repaired P0", "|Repaired - Hist|"]
        views = [
            (ht[cz, :, :], rt[cz, :, :], diff[cz, :, :], "Axial"),
            (ht[:, cy, :], rt[:, cy, :], diff[:, cy, :], "Coronal"),
            (ht[:, :, cx], rt[:, :, cx], diff[:, :, cx], "Sagittal"),
        ]
        for r_idx, (h_sl, r_sl, d_sl, vname) in enumerate(views):
            for c_idx, (sl, cmap, vmax) in enumerate([(h_sl, "gray", 1.0), (r_sl, "gray", 1.0), (d_sl, "hot", 1.0)]):
                ax = axes[r_idx, c_idx]
                ax.imshow(sl, cmap=cmap, vmin=0.0, vmax=vmax, origin="lower")
                ax.axis("off")
                if r_idx == 0:
                    ax.set_title(titles[c_idx])
                if c_idx == 0:
                    ax.text(2, 4, vname, color="yellow", fontsize=8, fontweight="bold")

        rm = rep_meta[(ap, v_idx)]
        v3r = v3_map[(ap, v_idx)]
        fig.suptitle(
            f"{vid} | {rm['num_candidate_stacks']} stacks -> {rm['selected_stack']}\n"
            f"MAE={diff.mean():.4f}, MaxDiff={diff.max():.4f}, z_span={v3r['z_span_mm']:.1f}mm, dz={v3r['dz_median_mm']:.2f}mm",
            fontsize=10,
        )
        fig.tight_layout()
        fig.savefig(OVERLAY_DIR / f"{vid}.png", dpi=130)
        plt.close(fig)

        # Discontinuity heuristic: max slice-to-slice MAE jump inside repaired P0 vs historical P0
        h_zjump = float(np.abs(np.diff(ht, axis=0)).mean(axis=(1, 2)).max())
        r_zjump = float(np.abs(np.diff(rt, axis=0)).mean(axis=(1, 2)).max())
        needs_review = (diff.mean() > 0.25) or (r_zjump > 0.15)
        qa_rows.append({
            "volume_id": vid,
            "num_candidate_stacks": int(rm["num_candidate_stacks"]),
            "selected_stack": rm["selected_stack"],
            "n_slices_selected": int(v3r["n_slices"]),
            "z_span_mm": float(v3r["z_span_mm"]),
            "dz_median_mm": float(v3r["dz_median_mm"]),
            "hist_pad_frac": float((ht == 0.0).mean()),
            "rep_pad_frac": float((rt == 0.0).mean()),
            "hist_mean": float(ht.mean()),
            "rep_mean": float(rt.mean()),
            "mae": float(diff.mean()),
            "max_abs_diff": float(diff.max()),
            "hist_max_z_jump": h_zjump,
            "rep_max_z_jump": r_zjump,
            "flag_human_review": bool(needs_review),
        })
    return pd.DataFrame(qa_rows).sort_values("mae", ascending=False).reset_index(drop=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((REPO_ROOT / "runs" / "phase10b" / "frozen_v3_training_manifest.json").read_text())
    pindex = json.loads((CM_ROOT / "data" / "processed" / "patient_index.json").read_text())

    inv = inventory_b00_checkpoints()
    tensor_df, tensor_summary = audit_87_tensors(manifest, pindex)
    ranking_audit = analyze_h1_vs_h2_ranking(manifest, pindex, tensor_df)
    repair_qa_df = make_23_repair_overlays(manifest, pindex)

    tensor_df.to_csv(OUT_TENSOR_CSV, index=False)
    repair_qa_df.to_csv(OUT_REPAIR_CSV, index=False)
    out = {
        "b00_checkpoint_inventory": inv,
        "tensor_audit_87": tensor_summary,
        "h1_vs_h2_ranking_audit": ranking_audit,
        "repair_qa_23_summary": {
            "n_repaired": len(repair_qa_df),
            "n_flagged_review": int(repair_qa_df["flag_human_review"].sum()),
            "flagged_volume_ids": repair_qa_df[repair_qa_df["flag_human_review"]]["volume_id"].tolist(),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}, {OUT_TENSOR_CSV}, {OUT_REPAIR_CSV}, and {len(repair_qa_df)} overlays.")
    print("Inventory:", inv)
    print("Tensor audit:", tensor_summary)
    print("Max unchanged CPU logit diff:", ranking_audit["max_unchanged_cpu_logit_diff"])
    print("Pair group 3-seed mean (all):", ranking_audit["pair_group_3seed_mean"]["all"])
    print("Pair group 3-seed mean (within):", ranking_audit["pair_group_3seed_mean"]["within"])
    print("Pair group 3-seed mean (cross):", ranking_audit["pair_group_3seed_mean"]["cross"])
    print("Flagged for human review:", out["repair_qa_23_summary"])


if __name__ == "__main__":
    main()

