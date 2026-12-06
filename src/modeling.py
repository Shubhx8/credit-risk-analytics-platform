"""
modeling.py — Credit Risk Analytics & Portfolio Assessment
-----------------------------------------------------------------
Trains and benchmarks two complementary default-prediction models on the
cleaned applicant dataset:

1. Logistic Regression on WOE-transformed features — the primary
   interpretable, regulator-auditable scoring model convertible to additive
   point scores.
2. XGBoost on raw cleaned features — the nonlinear gradient-boosted
   benchmark quantifying the interpretability-vs-discrimination tradeoff.

Models are evaluated on a stratified 25% hold-out test split using AUC-ROC,
Gini (= 2*AUC - 1), and Kolmogorov-Smirnov (KS) separation.
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve
import xgboost as xgb

from woe_scorecard import add_woe_features

FEATURES = [
    "revolving_utilization", "age", "late_30_59_count", "debt_ratio",
    "monthly_income", "open_credit_lines", "late_90_plus_count",
    "real_estate_loans", "late_60_89_count", "dependents",
]
TARGET = "default_flag"


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Kolmogorov-Smirnov statistic: max distance between the cumulative
    distribution of scores for goods vs bads. The standard scorecard
    discrimination metric alongside AUC."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(np.abs(tpr - fpr)))


def gini_from_auc(auc: float) -> float:
    return 2 * auc - 1


def map_feature_to_woe(series: pd.Series, edges: np.ndarray, lookup: dict) -> tuple[pd.Series, int]:
    """Map a numeric series onto training-fitted WOE bins with nearest-bin fallback."""
    edges_arr = np.asarray(edges, dtype=float)
    binned = pd.cut(series, bins=edges_arr, include_lowest=True)
    mapped = binned.astype(str).map(lookup)
    n_fallback = int(mapped.isna().sum())
    if n_fallback > 0:
        woe_vals = list(lookup.values())
        below_mask = mapped.isna() & (series <= edges_arr[0])
        above_mask = mapped.isna() & (series >= edges_arr[-1])
        mapped = mapped.copy()
        mapped.loc[below_mask] = woe_vals[0]
        mapped.loc[above_mask] = woe_vals[-1]
        still_na = mapped.isna()
        if still_na.any():
            finite_edges = np.where(np.isfinite(edges_arr), edges_arr, np.sign(edges_arr) * 1e12)
            midpoints = 0.5 * (finite_edges[:-1] + finite_edges[1:])
            nearest_idx = np.abs(series.loc[still_na].to_numpy()[:, None] - midpoints[None, :]).argmin(axis=1)
            mapped.loc[still_na] = [woe_vals[min(int(i), len(woe_vals) - 1)] for i in nearest_idx]
    return mapped.astype(float), n_fallback


def main():
    df = pd.read_csv("data/processed/credit_clean.csv")

    train_df, test_df = train_test_split(
        df, test_size=0.25, random_state=42, stratify=df[TARGET]
    )

    # ---- Model 1: Logistic Regression scorecard on WOE features ----
    train_woe, woe_maps = add_woe_features(train_df, FEATURES, TARGET)
    woe_cols = [f"{f}_woe" for f in FEATURES]

    # Apply the *training-set-fitted* WOE bins to the test set -- this is
    # the step that's easy to get wrong (refitting WOE on test data would
    # leak label information). Each test row is mapped into the bin edges
    # learned from training data only, then assigned that bin's WOE value.
    test_woe = test_df.copy()
    total_fallback_rows = 0
    for f in FEATURES:
        edges = woe_maps[f]["edges"]
        lookup = woe_maps[f]["lookup"]
        mapped_col, n_fallback = map_feature_to_woe(test_df[f], edges, lookup)
        test_woe[f"{f}_woe"] = mapped_col
        total_fallback_rows += n_fallback
    print(f"[modeling] unseen-bin fallback applied to {total_fallback_rows} test feature values")

    logreg = LogisticRegression(max_iter=1000)
    logreg.fit(train_woe[woe_cols], train_woe[TARGET])
    logreg_test_scores = logreg.predict_proba(test_woe[woe_cols])[:, 1]

    # ---- Model 2: XGBoost on raw features ----
    xgb_model = xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        eval_metric="auc", random_state=42,
        scale_pos_weight=(train_df[TARGET] == 0).sum() / (train_df[TARGET] == 1).sum(),
    )
    xgb_model.fit(train_df[FEATURES], train_df[TARGET])
    xgb_test_scores = xgb_model.predict_proba(test_df[FEATURES])[:, 1]

    # ---- Evaluation ----
    results = {}
    for name, y_score in [("logistic_regression_woe", logreg_test_scores),
                           ("xgboost", xgb_test_scores)]:
        auc = roc_auc_score(test_df[TARGET], y_score)
        results[name] = {
            "auc_roc": round(auc, 4),
            "gini": round(gini_from_auc(auc), 4),
            "ks_statistic": round(ks_statistic(test_df[TARGET].values, y_score), 4),
        }

    print(json.dumps(results, indent=2))

    with open("reports/model_performance.json", "w") as f:
        json.dump(results, f, indent=2)

    # Save logistic regression coefficients -- the actual interpretable
    # "scorecard" output a risk team would review.
    coef_df = pd.DataFrame({
        "feature": woe_cols,
        "coefficient": logreg.coef_[0],
    }).sort_values("coefficient", ascending=False)
    coef_df.to_csv("reports/logistic_scorecard_coefficients.csv", index=False)
    print("\nLogistic regression scorecard coefficients (on WOE features):")
    print(coef_df.to_string(index=False))

    # Save XGBoost feature importance for comparison.
    importance_df = pd.DataFrame({
        "feature": FEATURES,
        "importance": xgb_model.feature_importances_,
    }).sort_values("importance", ascending=False)
    importance_df.to_csv("reports/xgboost_feature_importance.csv", index=False)

    # Persist test-set predictions for the dashboard / SHAP step.
    test_out = test_df.copy()
    test_out["logreg_score"] = logreg_test_scores
    test_out["xgb_score"] = xgb_test_scores
    test_out.to_csv("data/processed/test_predictions.csv", index=False)

    import joblib
    joblib.dump(xgb_model, "reports/xgb_model.joblib")
    joblib.dump(logreg, "reports/logreg_model.joblib")
    with open("reports/woe_maps.json", "w") as f:
        json.dump({k: {"edges": v["edges"].tolist(), "lookup": v["lookup"]} for k, v in woe_maps.items()}, f, indent=2)


if __name__ == "__main__":
    main()
