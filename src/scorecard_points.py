"""
scorecard_points.py — Credit Risk Analytics & Portfolio Assessment
-------------------------------------------------------------------------
Converts the trained Logistic Regression WOE model into an industry-standard
additive points-based credit scorecard:
    Score = Offset + Factor * ln(P(good) / P(bad))
where:
    Factor = PDO / ln(2)
    Offset = BaseScore - Factor * ln(BaseOdds)

Defaults: BaseScore = 600 at 50:1 good-to-bad odds, PDO = 20 points to
double the odds. Prints the scaling parameters and a points-per-bin table
for every feature, and writes `reports/scorecard_points_table.csv`.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from modeling import FEATURES, TARGET, map_feature_to_woe

DATA_PATH = Path("data/processed/credit_clean.csv")
MODEL_PATH = Path("reports/logreg_model.joblib")
WOE_MAPS_PATH = Path("reports/woe_maps.json")
OUT_PATH = Path("reports/scorecard_points_table.csv")


def compute_scaling(base_score: float = 600.0, pdo: float = 20.0, base_odds: float = 50.0) -> tuple[float, float]:
    """Return (factor, offset) for standard scorecard log-odds scaling."""
    factor = pdo / np.log(2.0)
    offset = base_score - factor * np.log(base_odds)
    return float(factor), float(offset)


def build_points_table(
    logreg,
    woe_maps: dict,
    features: list[str] = FEATURES,
    base_score: float = 600.0,
    pdo: float = 20.0,
    base_odds: float = 50.0,
) -> tuple[pd.DataFrame, dict]:
    """Build a bin-level scorecard points table for all features."""
    factor, offset = compute_scaling(base_score=base_score, pdo=pdo, base_odds=base_odds)
    intercept = float(logreg.intercept_[0])
    coefs = {f: float(c) for f, c in zip(features, logreg.coef_[0])}

    # Model predicts log(P(bad)/P(good)) = intercept + sum(beta_j * WOE_j).
    # Since ln(good/bad) = -logit, Score = (offset - factor * intercept) + sum(-factor * beta_j * WOE_j).
    base_points = offset - factor * intercept
    per_feature_base = base_points / len(features)

    rows = []
    for f in features:
        beta = coefs[f]
        for bin_label, woe_val in woe_maps[f]["lookup"].items():
            woe_points = -factor * beta * float(woe_val)
            allocated_points = per_feature_base + woe_points
            rows.append({
                "feature": f,
                "bin": bin_label,
                "woe": round(float(woe_val), 6),
                "coefficient": round(beta, 6),
                "woe_points": round(woe_points, 2),
                "allocated_points": round(allocated_points, 2),
                "rounded_points": int(round(allocated_points)),
            })

    meta = {
        "base_score": base_score,
        "pdo": pdo,
        "base_odds": base_odds,
        "factor": factor,
        "offset": offset,
        "intercept": intercept,
        "base_points": base_points,
        "per_feature_base": per_feature_base,
    }
    return pd.DataFrame(rows), meta


def score_applicants(
    df: pd.DataFrame,
    logreg,
    woe_maps: dict,
    features: list[str] = FEATURES,
    base_score: float = 600.0,
    pdo: float = 20.0,
    base_odds: float = 50.0,
) -> np.ndarray:
    """Compute continuous credit scorecard points for each row in df."""
    factor, offset = compute_scaling(base_score=base_score, pdo=pdo, base_odds=base_odds)
    X_woe = np.column_stack([
        map_feature_to_woe(df[f], woe_maps[f]["edges"], woe_maps[f]["lookup"])[0].to_numpy()
        for f in features
    ])
    logit_bad = float(logreg.intercept_[0]) + X_woe @ logreg.coef_[0]
    return offset - factor * logit_bad


def main():
    parser = argparse.ArgumentParser(description="Convert WOE logistic model to credit scorecard points.")
    parser.add_argument("--base-score", type=float, default=600.0)
    parser.add_argument("--pdo", type=float, default=20.0)
    parser.add_argument("--base-odds", type=float, default=50.0)
    args = parser.parse_args()

    logreg = joblib.load(MODEL_PATH)
    woe_maps = json.loads(WOE_MAPS_PATH.read_text(encoding="utf-8"))
    points_df, meta = build_points_table(
        logreg, woe_maps, FEATURES,
        base_score=args.base_score, pdo=args.pdo, base_odds=args.base_odds,
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    points_df.to_csv(OUT_PATH, index=False)

    print("=== Scorecard Point-Conversion Parameters ===")
    print(f"Base Score : {meta['base_score']:.1f} (at {meta['base_odds']:.1f}:1 good/bad odds)")
    print(f"PDO        : {meta['pdo']:.1f} points to double the odds")
    print(f"Factor     : {meta['factor']:.4f}")
    print(f"Offset     : {meta['offset']:.4f}")
    print(f"Intercept  : {meta['intercept']:.6f}")
    print(f"Base Points: {meta['base_points']:.2f} ({meta['per_feature_base']:.2f} allocated per feature)")
    print(f"\nSaved points-per-bin table to {OUT_PATH} ({len(points_df)} bins across {len(FEATURES)} features)\n")

    print("=== Points Per Bin Table (All Features) ===")
    print(points_df.to_string(index=False))

    df = pd.read_csv(DATA_PATH)
    train_df, test_df = train_test_split(df, test_size=0.25, random_state=42, stratify=df[TARGET])
    for split_name, split_df in [("Train", train_df), ("Test", test_df)]:
        scores = score_applicants(
            split_df, logreg, woe_maps, FEATURES,
            base_score=args.base_score, pdo=args.pdo, base_odds=args.base_odds,
        )
        print(
            f"\n{split_name} score distribution (n={len(split_df):,}): "
            f"min={scores.min():.1f}, p5={np.percentile(scores, 5):.1f}, "
            f"median={np.median(scores):.1f}, mean={scores.mean():.1f}, "
            f"p95={np.percentile(scores, 95):.1f}, max={scores.max():.1f}"
        )


if __name__ == "__main__":
    main()
