#!/usr/bin/env python3
"""Phase 10F: Acquisition/geometry metadata (M1) vs foreground image content (M2) vs combined (M3)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import kurtosis, skew
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
CM_ROOT = Path("/home/gokul-p/Project/Cancer-Mamba")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.analyze_phase10c import FOLDS, SEEDS_20, pairwise_auc_decomposition

OUT_DIR = REPO_ROOT / "runs" / "phase10f"
OUT_JSON = OUT_DIR / "phase10f_results.json"
OUT_FEATURES_CSV = OUT_DIR / "patient_features_deidentified.csv"
OUT_OOF_CSV = OUT_DIR / "patient_oof_predictions_deidentified.csv"

M1_NUM_COLS = [
    "pixel_spacing_x_mm",
    "dz_median_mm",
    "z_span_mm",
    "n_slices",
    "eff_iso_mm",
    "pad_frac_80cube",
    "series_count",
    "any_repaired_stack",
    "contrast_recorded",
]
M1_CAT_COLS = ["manufacturer", "kernel"]
M2_NUM_COLS = [
    "fg_mean",
    "fg_std",
    "fg_skew",
    "fg_kurt",
    "fg_q10",
    "fg_q50",
    "fg_q90",
    "fg_iqr",
    "fg_grad_mean",
    "fg_grad_std",
]


def extract_foreground_image_features(vol: np.ndarray) -> Dict[str, float]:
    """Extract compact intensity & gradient features strictly inside valid non-padding foreground (vol > 0)."""
    v = vol.astype(np.float32)
    mask = v > 0.0
    vals = v[mask]
    if vals.size == 0:
        return {k: 0.0 for k in M2_NUM_COLS}

    q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
    gz, gy, gx = np.gradient(v)
    gmag = np.sqrt(gz ** 2 + gy ** 2 + gx ** 2)[mask]
    return {
        "fg_mean": float(np.mean(vals)),
        "fg_std": float(np.std(vals)),
        "fg_skew": float(skew(vals)),
        "fg_kurt": float(kurtosis(vals)),
        "fg_q10": float(q10),
        "fg_q50": float(q50),
        "fg_q90": float(q90),
        "fg_iqr": float(q75 - q25),
        "fg_grad_mean": float(np.mean(gmag)),
        "fg_grad_std": float(np.std(gmag)),
    }


def build_patient_table() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    import pydicom
    from scripts.experiments.run_phase10b_stage2_prep import _select_repaired_files, get_sorted_dicom_files

    manifest = json.loads((REPO_ROOT / "runs" / "phase10b" / "frozen_v3_training_manifest.json").read_text())
    pindex = json.loads((CM_ROOT / "data" / "processed" / "patient_index.json").read_text())
    m1 = json.loads((CM_ROOT / "data" / "manifests" / "manifest_v1.json").read_text())
    smap = {s["series_id"]: s for s in m1["series"]}
    v3_df = pd.read_csv(REPO_ROOT / "runs" / "phase10b" / "selection_manifest_v3.csv")
    p1_qa = pd.read_csv(REPO_ROOT / "runs" / "phase10b" / "p1_qa_summary.csv")

    v3_map = {(r["anon_pid"], int(r["vol_idx"])): r for _, r in v3_df.iterrows()}
    qa_map = {(r["anon_pid"], int(r["vol_idx"])): r for _, r in p1_qa.iterrows()}

    series_rows = []
    for e in manifest["entries"]:
        ap = e["anon_pid"]
        vid = e["volume_id"]
        v_idx = int(vid.split("_vol")[1])
        pid = e["patient_id"]
        sid = pindex[pid]["volumes"][v_idx - 1]["series_id"]
        raw_dir = CM_ROOT / smap[sid]["path"]
        f0 = (
            _select_repaired_files(raw_dir, sid)["files"][0]
            if e["stage1c_status"] == "repaired_stack"
            else get_sorted_dicom_files(raw_dir, sid)[0]
        )
        ds = pydicom.dcmread(f0, stop_before_pixels=True)
        ps = ds.get("PixelSpacing", None)
        px_mm = float(ps[0]) if ps is not None else np.nan
        mfr = str(ds.get("Manufacturer", "MISSING")).strip() or "MISSING"
        kern = str(ds.get("ConvolutionKernel", "MISSING")).strip() or "MISSING"
        cb = ds.get("ContrastBolusAgent", None)
        contrast_rec = 1.0 if (cb is not None and str(cb).strip() != "") else 0.0

        vr = v3_map[(ap, v_idx)]
        qr = qa_map[(ap, v_idx)]
        vol = torch.load(REPO_ROOT / e["p1_rel_path"], map_location="cpu", weights_only=False)["volume"].squeeze().numpy()
        img_feats = extract_foreground_image_features(vol)

        row = {
            "anon_pid": ap,
            "patient_id": pid,
            "volume_id": vid,
            "fold": int(e["fold"]),
            "true_label": int(e["label"]),
            "pixel_spacing_x_mm": px_mm,
            "dz_median_mm": float(vr["dz_median_mm"]),
            "z_span_mm": float(vr["z_span_mm"]),
            "n_slices": float(vr["n_slices"]),
            "eff_iso_mm": float(qr["eff_iso_mm"]),
            "pad_frac_80cube": float(qr["pad_frac_80cube"]),
            "is_repaired": 1.0 if e["stage1c_status"] == "repaired_stack" else 0.0,
            "contrast_recorded": contrast_rec,
            "manufacturer": mfr,
            "kernel": kern,
        }
        row.update(img_feats)
        series_rows.append(row)

    sdf = pd.DataFrame(series_rows)
    pat_rows = []
    for ap, grp in sdf.groupby("anon_pid", sort=True):
        prow: Dict[str, Any] = {
            "anon_pid": ap,
            "patient_id": grp["patient_id"].iloc[0],
            "fold": int(grp["fold"].iloc[0]),
            "true_label": int(grp["true_label"].iloc[0]),
            "series_count": float(len(grp)),
            "any_repaired_stack": float(grp["is_repaired"].max()),
            "contrast_recorded": float(grp["contrast_recorded"].max()),
            "manufacturer": str(grp["manufacturer"].mode().iloc[0]),
            "kernel": str(grp["kernel"].mode().iloc[0]),
        }
        for col in [
            "pixel_spacing_x_mm", "dz_median_mm", "z_span_mm", "n_slices", "eff_iso_mm", "pad_frac_80cube"
        ] + M2_NUM_COLS:
            prow[col] = float(grp[col].mean())
        pat_rows.append(prow)

    pdf = pd.DataFrame(pat_rows).sort_values("anon_pid").reset_index(drop=True)
    meta_summary = {
        "n_patients": len(pdf),
        "n_series": len(sdf),
        "missing_pixel_spacing_series": int(sdf["pixel_spacing_x_mm"].isna().sum()),
        "contrast_recorded_patients": int((pdf["contrast_recorded"] == 1).sum()),
        "contrast_missing_patients": int((pdf["contrast_recorded"] == 0).sum()),
        "manufacturer_counts": pdf["manufacturer"].value_counts().to_dict(),
        "kernel_counts": pdf["kernel"].value_counts().to_dict(),
    }
    return pdf, meta_summary


def _make_pipeline(num_cols: List[str], cat_cols: List[str]) -> Pipeline:
    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols))
    if cat_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=3, sparse_output=False), cat_cols))
    pre = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced", random_state=42)),
    ])


def fit_eval_oof(
    pdf: pd.DataFrame,
    y_override: np.ndarray | None,
    num_cols: List[str],
    cat_cols: List[str],
    is_m0: bool = False,
) -> pd.DataFrame:
    y_all = pdf["true_label"].to_numpy() if y_override is None else y_override
    folds = pdf["fold"].to_numpy()
    probs = np.zeros(len(pdf), dtype=np.float64)

    for f in FOLDS:
        tr_mask = folds != f
        va_mask = folds == f
        if is_m0:
            probs[va_mask] = float(np.mean(y_all[tr_mask]))
        else:
            pipe = _make_pipeline(num_cols, cat_cols)
            pipe.fit(pdf.loc[tr_mask, num_cols + cat_cols], y_all[tr_mask])
            probs[va_mask] = pipe.predict_proba(pdf.loc[va_mask, num_cols + cat_cols])[:, 1]

    return pd.DataFrame({
        "anon_pid": pdf["anon_pid"],
        "patient_id": pdf["patient_id"],
        "fold": folds,
        "true_label": y_all,
        "predicted_prob": probs,
    })


def summarize_oof(df: pd.DataFrame) -> Dict[str, Any]:
    dec = pairwise_auc_decomposition(df)
    fold_aucs = {
        f"fold_{f}": float(roc_auc_score(df[df["fold"] == f]["true_label"], df[df["fold"] == f]["predicted_prob"]))
        for f in FOLDS
    }
    return {
        "within_fold_pair_weighted_auc": dec["within_fold_pair_weighted_auc"],
        "pooled_oof_auc": dec["pooled_auc"],
        "cross_fold_auc": dec["cross_fold_auc"],
        "fold_aucs": fold_aucs,
        "brier_score": float(brier_score_loss(df["true_label"], df["predicted_prob"])),
        "average_precision": float(average_precision_score(df["true_label"], df["predicted_prob"])),
    }


def stratified_patient_bootstrap(
    dfs: Dict[str, pd.DataFrame],
    contrasts: List[Tuple[str, str, str]],
    n_boot: int = 5000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Stratified by (fold, true_label), reusing exact patient indices across all models."""
    ref_df = dfs["M1"]
    folds = ref_df["fold"].to_numpy()
    labels = ref_df["true_label"].to_numpy()
    strata = [np.where((folds == f) & (labels == y))[0] for f in FOLDS for y in (0, 1)]

    probs_map = {k: df["predicted_prob"].to_numpy() for k, df in dfs.items()}
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    same_fold_template = (folds[pos_idx][:, None] == folds[neg_idx][None, :])

    def _stats_on_idx(idx_vec: np.ndarray) -> Dict[str, Tuple[float, float]]:
        y_b = labels[idx_vec]
        f_b = folds[idx_vec]
        p_m = np.where(y_b == 1)[0]
        n_m = np.where(y_b == 0)[0]
        same_f = (f_b[p_m][:, None] == f_b[n_m][None, :])
        out = {}
        for name, p_arr in probs_map.items():
            pb = p_arr[idx_vec]
            w = (pb[p_m][:, None] > pb[n_m][None, :]).astype(float) + 0.5 * (pb[p_m][:, None] == pb[n_m][None, :])
            out[name] = (float(w[same_f].mean()), float(w.mean()))
        return out

    rng = np.random.default_rng(seed)
    boot_within = {c[0]: [] for c in contrasts}
    boot_pooled = {c[0]: [] for c in contrasts}

    for _ in range(n_boot):
        sampled = np.concatenate([rng.choice(s_idx, size=len(s_idx), replace=True) for s_idx in strata])
        st = _stats_on_idx(sampled)
        for cname, cand, ref in contrasts:
            boot_within[cname].append(st[cand][0] - st[ref][0])
            boot_pooled[cname].append(st[cand][1] - st[ref][1])

    obs = _stats_on_idx(np.arange(len(ref_df)))
    res = {}
    for cname, cand, ref in contrasts:
        aw = np.asarray(boot_within[cname])
        ap = np.asarray(boot_pooled[cname])
        res[cname] = {
            "within_obs_delta": float(obs[cand][0] - obs[ref][0]),
            "within_boot_se": float(np.std(aw, ddof=1)),
            "within_ci_95": [float(np.percentile(aw, 2.5)), float(np.percentile(aw, 97.5))],
            "pooled_obs_delta": float(obs[cand][1] - obs[ref][1]),
            "pooled_boot_se": float(np.std(ap, ddof=1)),
            "pooled_ci_95": [float(np.percentile(ap, 2.5)), float(np.percentile(ap, 97.5))],
            "n_replicates": n_boot,
        }
    return res


def lofo_sensitivity(dfs: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    res = {}
    for f_drop in FOLDS:
        row = {}
        for cname, cand, ref in [("M3_minus_M1", "M3", "M1"), ("M2_minus_M1", "M2", "M1")]:
            dc = dfs[cand][dfs[cand]["fold"] != f_drop]
            dr = dfs[ref][dfs[ref]["fold"] != f_drop]
            # Pair-weighted within-fold on remaining 4 folds + pooled on remaining 4 folds
            def _aucs(d: pd.DataFrame) -> Tuple[float, float]:
                pos = d[d["true_label"] == 1]
                neg = d[d["true_label"] == 0]
                pp = pos["predicted_prob"].to_numpy()[:, None]
                pn = neg["predicted_prob"].to_numpy()[None, :]
                w = (pp > pn).astype(float) + 0.5 * (pp == pn).astype(float)
                sf = (pos["fold"].to_numpy()[:, None] == neg["fold"].to_numpy()[None, :])
                return float(w[sf].mean()), float(w.mean())
            wc, pc = _aucs(dc)
            wr, pr = _aucs(dr)
            row[cname] = {"within_delta": wc - wr, "pooled_delta": pc - pr}
        res[f"omit_fold_{f_drop}"] = row
    return res


def run_permutations_m3_minus_m1(
    pdf: pd.DataFrame,
    obs_within_delta: float,
    n_perm: int = 999,
    seed: int = 2026,
) -> Dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    folds = pdf["fold"].to_numpy()
    y_orig = pdf["true_label"].to_numpy()
    fold_indices = [np.where(folds == f)[0] for f in FOLDS]

    null_deltas = []
    for _ in range(n_perm):
        y_perm = y_orig.copy()
        for f_idx in fold_indices:
            y_perm[f_idx] = rng.permutation(y_orig[f_idx])
        df1 = fit_eval_oof(pdf, y_perm, M1_NUM_COLS, M1_CAT_COLS, is_m0=False)
        df3 = fit_eval_oof(pdf, y_perm, M1_NUM_COLS + M2_NUM_COLS, M1_CAT_COLS, is_m0=False)
        d1 = pairwise_auc_decomposition(df1)["within_fold_pair_weighted_auc"]
        d3 = pairwise_auc_decomposition(df3)["within_fold_pair_weighted_auc"]
        null_deltas.append(d3 - d1)

    arr = np.asarray(null_deltas)
    p_ge = float((1 + np.sum(arr >= obs_within_delta)) / (len(arr) + 1))
    p_two = float((1 + np.sum(np.abs(arr) >= abs(obs_within_delta))) / (len(arr) + 1))
    return {
        "n_permutations": len(arr),
        "rng_seed": seed,
        "duration_sec": round(time.time() - t0, 2),
        "obs_within_delta": float(obs_within_delta),
        "null_mean": float(np.mean(arr)),
        "null_sd": float(np.std(arr, ddof=1)),
        "null_q05": float(np.percentile(arr, 5)),
        "null_q95": float(np.percentile(arr, 95)),
        "p_one_sided_ge": p_ge,
        "p_two_sided_abs": p_two,
    }


def load_b11_480_comparison(pdf: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    b11_dir = REPO_ROOT / "runs" / "phase10b_matrix" / "B11"
    seed_within, seed_pooled = [], []
    all_rows = []
    for seed in SEEDS_20:
        rows = []
        for f in FOLDS:
            rec = json.loads((b11_dir / f"s{seed}_f{f}.json").read_text())
            for r in rec["budgets"]["480"]["val_patient_table"]:
                rows.append({
                    "patient_id": r["patient_id"],
                    "true_label": int(r["true_label"]),
                    "predicted_prob": float(r["predicted_prob"]),
                    "fold": f,
                })
        df_s = pd.DataFrame(rows).sort_values("patient_id").reset_index(drop=True)
        dec = pairwise_auc_decomposition(df_s)
        seed_within.append(dec["within_fold_pair_weighted_auc"])
        seed_pooled.append(dec["pooled_auc"])
        all_rows.append(df_s.assign(seed=seed))

    ens_df = (
        pd.concat(all_rows, ignore_index=True)
        .groupby(["patient_id", "fold", "true_label"], as_index=False)["predicted_prob"]
        .mean()
        .merge(pdf[["patient_id", "anon_pid"]], on="patient_id")
        .sort_values("anon_pid")
        .reset_index(drop=True)
    )
    ens_summary = summarize_oof(ens_df)
    return ens_df, {
        "mean_seed_pooled_auc": float(np.mean(seed_pooled)),
        "sd_seed_pooled_auc": float(np.std(seed_pooled, ddof=1)),
        "mean_seed_within_auc": float(np.mean(seed_within)),
        "sd_seed_within_auc": float(np.std(seed_within, ddof=1)),
        "ensemble_avg_predictions_summary": ens_summary,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf, meta_summary = build_patient_table()

    # Drop raw patient_id when saving de-identified feature table
    deid_cols = ["anon_pid", "fold", "true_label", "series_count", "any_repaired_stack", "contrast_recorded", "manufacturer", "kernel"] + [
        c for c in M1_NUM_COLS if c not in ("series_count", "any_repaired_stack", "contrast_recorded")
    ] + M2_NUM_COLS
    pdf[deid_cols].to_csv(OUT_FEATURES_CSV, index=False)

    dfs = {
        "M0": fit_eval_oof(pdf, None, [], [], is_m0=True),
        "M1": fit_eval_oof(pdf, None, M1_NUM_COLS, M1_CAT_COLS),
        "M2": fit_eval_oof(pdf, None, M2_NUM_COLS, []),
        "M3": fit_eval_oof(pdf, None, M1_NUM_COLS + M2_NUM_COLS, M1_CAT_COLS),
    }
    b11_ens_df, b11_info = load_b11_480_comparison(pdf)
    dfs["B11_20seed_avg"] = b11_ens_df

    summaries = {k: summarize_oof(v) for k, v in dfs.items()}

    # Save de-identified OOF predictions
    oof_out = pdf[["anon_pid", "fold", "true_label"]].copy()
    for k, d in dfs.items():
        m = d.sort_values("anon_pid").reset_index(drop=True)
        assert m["anon_pid"].tolist() == oof_out["anon_pid"].tolist()
        oof_out[f"prob_{k}"] = m["predicted_prob"]
    oof_out.to_csv(OUT_OOF_CSV, index=False)

    contrasts_list = [
        ("M3_minus_M1", "M3", "M1"),
        ("M2_minus_M1", "M2", "M1"),
        ("M2_minus_M0", "M2", "M0"),
        ("M1_minus_M0", "M1", "M0"),
        ("M3_minus_B11_avg", "M3", "B11_20seed_avg"),
    ]
    boot = stratified_patient_bootstrap(dfs, contrasts_list, n_boot=5000, seed=2026)
    lofo = lofo_sensitivity(dfs)
    perm = run_permutations_m3_minus_m1(pdf, boot["M3_minus_M1"]["within_obs_delta"], n_perm=999, seed=2026)

    out = {
        "metadata_summary": meta_summary,
        "models": summaries,
        "b11_480_20seed_comparison": b11_info,
        "stratified_bootstrap_5000": boot,
        "lofo_sensitivity": lofo,
        "permutation_null_m3_minus_m1_999": perm,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}, {OUT_FEATURES_CSV}, {OUT_OOF_CSV}")
    for k, s in summaries.items():
        print(f"{k:14s}: within={s['within_fold_pair_weighted_auc']:.4f}, pooled={s['pooled_oof_auc']:.4f}, brier={s['brier_score']:.4f}, AP={s['average_precision']:.4f}")
    for cname, cv in boot.items():
        print(f"{cname:16s}: within={cv['within_obs_delta']:+.4f} {cv['within_ci_95']}, pooled={cv['pooled_obs_delta']:+.4f} {cv['pooled_ci_95']}")
    print("Perm 999 M3-M1 within:", perm)


if __name__ == "__main__":
    main()

