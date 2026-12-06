"""
psi_monitoring.py — Credit Risk Analytics & Portfolio Assessment
-----------------------------------------------------------------------
Computes Population Stability Index (PSI) between the training and test sets
for every model feature (using training-fitted WOE bin edges) and for the final
scorecard score (using training-set score decile edges).

Industry thresholds:
    PSI < 0.10        : no significant shift (stable)
    0.10 <= PSI < 0.25: moderate shift (monitor)
    PSI >= 0.25       : significant shift (investigate / recalibrate)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from modeling import FEATURES, TARGET
from scorecard_points import score_applicants

DATA_PATH = Path("data/processed/credit_clean.csv")
MODEL_PATH = Path("reports/logreg_model.joblib")
WOE_MAPS_PATH = Path("reports/woe_maps.json")
OUT_PATH = Path("reports/psi_report.csv")


def calculate_psi_from_binned(train_bins: pd.Series, test_bins: pd.Series, eps: float = 1e-6) -> float:
    """Calculate PSI = sum((pct_test - pct_train) * ln(pct_test / pct_train))."""
    categories = train_bins.cat.categories if hasattr(train_bins, "cat") else sorted(train_bins.unique())
    train_counts = train_bins.value_counts().reindex(categories, fill_value=0).astype(float)
    test_counts = test_bins.value_counts().reindex(categories, fill_value=0).astype(float)

    train_pct = np.clip(train_counts / train_counts.sum(), eps, None)
    test_pct = np.clip(test_counts / test_counts.sum(), eps, None)
    return float(np.sum((test_pct - train_pct) * np.log(test_pct / train_pct)))


def psi_status(psi_val: float) -> str:
    if psi_val < 0.10:
        return "stable (<0.10)"
    if psi_val < 0.25:
        return "moderate shift (0.10-0.25)"
    return "significant shift (>=0.25)"


def main():
    df = pd.read_csv(DATA_PATH)
    train_df, test_df = train_test_split(df, test_size=0.25, random_state=42, stratify=df[TARGET])
    logreg = joblib.load(MODEL_PATH)
    woe_maps = json.loads(WOE_MAPS_PATH.read_text(encoding="utf-8"))

    rows = []
    for f in FEATURES:
        edges = np.asarray(woe_maps[f]["edges"], dtype=float)
        # Extend outer edges to [-inf, inf] so any extreme test tail lands in an end bin
        extended_edges = edges.copy()
        extended_edges[0] = -np.inf
        extended_edges[-1] = np.inf
        train_binned = pd.cut(train_df[f], bins=extended_edges, include_lowest=True)
        test_binned = pd.cut(test_df[f], bins=extended_edges, include_lowest=True)
        psi_val = calculate_psi_from_binned(train_binned, test_binned)
        rows.append({
            "item": f,
            "kind": "feature",
            "n_bins": len(extended_edges) - 1,
            "psi": round(psi_val, 6),
            "status": psi_status(psi_val),
        })

    # Final scorecard point score PSI (using training score deciles)
    train_scores = score_applicants(train_df, logreg, woe_maps, FEATURES)
    test_scores = score_applicants(test_df, logreg, woe_maps, FEATURES)
    _, score_edges = pd.qcut(train_scores, q=10, duplicates="drop", retbins=True)
    score_edges[0] = -np.inf
    score_edges[-1] = np.inf
    train_score_bins = pd.cut(train_scores, bins=score_edges, include_lowest=True)
    test_score_bins = pd.cut(test_scores, bins=score_edges, include_lowest=True)
    score_psi = calculate_psi_from_binned(train_score_bins, test_score_bins)
    rows.append({
        "item": "final_scorecard_score",
        "kind": "score",
        "n_bins": len(score_edges) - 1,
        "psi": round(score_psi, 6),
        "status": psi_status(score_psi),
    })

    psi_df = pd.DataFrame(rows)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    psi_df.to_csv(OUT_PATH, index=False)

    print("=== Population Stability Index (Train vs Test) ===")
    print(f"Train n={len(train_df):,} | Test n={len(test_df):,}\n")
    print(psi_df.to_string(index=False))
    print(f"\nSaved PSI report to {OUT_PATH}")


if __name__ == "__main__":
    main()
