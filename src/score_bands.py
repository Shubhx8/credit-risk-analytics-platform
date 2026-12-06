"""
score_bands.py — Credit Risk Analytics & Portfolio Assessment
--------------------------------------------------------------------
Evaluates out-of-sample discrimination by building a score-band (decile) table
on the held-out TEST set only using the converted credit scorecard points
(base score 600, 20 points to double the odds, 50:1 base odds).

Outputs `reports/score_band_deciles_test.csv` and prints the full table.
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
OUT_PATH = Path("reports/score_band_deciles_test.csv")


def build_score_band_table(test_df: pd.DataFrame, test_scores: np.ndarray, target: str = TARGET) -> pd.DataFrame:
    """Group test applicants into 10 score deciles (lowest score = highest risk)."""
    tmp = pd.DataFrame({
        "score": test_scores,
        "default_flag": test_df[target].to_numpy(),
    })
    tmp["score_decile"] = pd.qcut(tmp["score"], q=10, labels=False, duplicates="drop") + 1

    grouped = (
        tmp.groupby("score_decile", observed=True)
        .agg(
            min_score=("score", "min"),
            max_score=("score", "max"),
            mean_score=("score", "mean"),
            n_applicants=("default_flag", "count"),
            n_defaults=("default_flag", "sum"),
        )
        .reset_index()
        .sort_values("score_decile")
    )

    total_applicants = grouped["n_applicants"].sum()
    total_defaults = grouped["n_defaults"].sum()
    test_default_rate_pct = 100.0 * total_defaults / total_applicants

    grouped["n_non_defaults"] = grouped["n_applicants"] - grouped["n_defaults"]
    grouped["pct_population"] = (100.0 * grouped["n_applicants"] / total_applicants).round(2)
    grouped["default_rate_pct"] = (100.0 * grouped["n_defaults"] / grouped["n_applicants"]).round(2)
    grouped["cumulative_defaults_pct"] = (100.0 * grouped["n_defaults"].cumsum() / total_defaults).round(2)
    grouped["lift_vs_test_avg"] = (grouped["default_rate_pct"] / test_default_rate_pct).round(2)
    grouped["min_score"] = grouped["min_score"].round(1)
    grouped["max_score"] = grouped["max_score"].round(1)
    grouped["mean_score"] = grouped["mean_score"].round(1)
    return grouped[
        [
            "score_decile",
            "min_score",
            "max_score",
            "mean_score",
            "n_applicants",
            "pct_population",
            "n_defaults",
            "n_non_defaults",
            "default_rate_pct",
            "cumulative_defaults_pct",
            "lift_vs_test_avg",
        ]
    ]


def main():
    df = pd.read_csv(DATA_PATH)
    _, test_df = train_test_split(df, test_size=0.25, random_state=42, stratify=df[TARGET])

    logreg = joblib.load(MODEL_PATH)
    woe_maps = json.loads(WOE_MAPS_PATH.read_text(encoding="utf-8"))
    test_scores = score_applicants(test_df, logreg, woe_maps, FEATURES)

    band_df = build_score_band_table(test_df, test_scores, TARGET)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    band_df.to_csv(OUT_PATH, index=False)

    test_rate = 100.0 * test_df[TARGET].mean()
    is_monotonic = bool(band_df["default_rate_pct"].is_monotonic_decreasing)
    print(f"=== Score-Band Default Rate by Decile (TEST Set Only, n={len(test_df):,}, avg default rate={test_rate:.2f}%) ===")
    print("Decile 1 = lowest scores (highest risk); Decile 10 = highest scores (lowest risk)\n")
    print(band_df.to_string(index=False))
    print(f"\nMonotonic risk decrease across deciles 1->10: {is_monotonic}")
    print(f"Saved score-band table to {OUT_PATH}")


if __name__ == "__main__":
    main()
