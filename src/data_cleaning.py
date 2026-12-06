"""
data_cleaning.py — Credit Risk Analytics & Portfolio Assessment
----------------------------------------------------------------------
Cleans and standardizes the raw consumer loan-applicant dataset
("Give Me Some Credit", 150,000 rows).

Documented raw data anomalies handled explicitly:
1. 609 exact duplicate records.
2. 1 record with age == 0 (invalid applicant age).
3. 269 raw records containing sentinel values 96 or 98 in delinquency counts.
4. MonthlyIncome missing in ~19.8% of raw rows (29,731 records).
5. NumberOfDependents missing in ~2.6% of raw rows (3,924 records).
6. Extreme right-tail outliers in RevolvingUtilizationOfUnsecuredLines and DebtRatio.
"""
import argparse

import numpy as np
import pandas as pd

RAW_PATH = "data/raw/cs-training.csv"
PROCESSED_PATH = "data/processed/credit_clean.csv"

RENAME_MAP = {
    "SeriousDlqin2yrs": "default_flag",
    "RevolvingUtilizationOfUnsecuredLines": "revolving_utilization",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "late_30_59_count",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "monthly_income",
    "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
    "NumberOfTimes90DaysLate": "late_90_plus_count",
    "NumberRealEstateLoansOrLines": "real_estate_loans",
    "NumberOfTime60-89DaysPastDueNotWorse": "late_60_89_count",
    "NumberOfDependents": "dependents",
}


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df = df.rename(columns=RENAME_MAP)
    return df


def clean(df: pd.DataFrame, fix_debt_ratio: bool = False) -> pd.DataFrame:
    df = df.copy()
    n_start = len(df)

    # 1. Drop exact duplicates.
    df = df.drop_duplicates()

    # 2. Drop the single age == 0 record — not a plausible adult applicant
    #    and too rare (n=1) to impute safely.
    df = df[df["age"] > 0]

    # 3. Sentinel 96/98 values in the three delinquency-count columns.
    #    Cap them at a "high but real" value (the 99.5th percentile of the
    #    remaining genuine values) instead of dropping ~270 rows outright,
    #    since the rows are otherwise complete and the default rate among
    #    them is informative (these applicants are flagged elsewhere too).
    late_cols = ["late_30_59_count", "late_60_89_count", "late_90_plus_count"]
    for col in late_cols:
        genuine = df.loc[~df[col].isin([96, 98]), col]
        cap = genuine.quantile(0.995)
        df.loc[df[col].isin([96, 98]), col] = cap

    # 4. MonthlyIncome: impute with the median *within age decade x
    #    dependents-present* group, which is more realistic than a single
    #    global median. Falls back to global median for any group with no
    #    observed income (shouldn't happen at this sample size).
    df["income_missing_flag"] = df["monthly_income"].isna().astype(int)
    age_decade = (df["age"] // 10) * 10
    has_dependents = (df["dependents"].fillna(0) > 0).astype(int)
    group_median = df.groupby([age_decade, has_dependents])["monthly_income"].transform("median")
    df["monthly_income"] = df["monthly_income"].fillna(group_median)
    df["monthly_income"] = df["monthly_income"].fillna(df["monthly_income"].median())

    # 5. NumberOfDependents: missing is plausibly "0 dependents reported"
    #    more often than a true unknown — impute with 0 and flag it so the
    #    model can still learn from "was this reported at all".
    df["dependents_missing_flag"] = df["dependents"].isna().astype(int)
    df["dependents"] = df["dependents"].fillna(0)

    # 6. Cap extreme outliers in ratio columns at the 99.5th percentile
    #    rather than removing rows — these are typically caused by a
    #    near-zero income denominator, and the rows still carry a valid
    #    default label that's useful at the capped value.
    #
    #    Optional improved debt_ratio treatment (--fix-debt-ratio):
    #    In the raw data, when MonthlyIncome is missing (or 0), DebtRatio
    #    was recorded as unscaled monthly dollar debt rather than a ratio
    #    (95.5% > 1, median 1,198 vs 0.29 for observed positive income).
    #    When fix_debt_ratio=True, divide missing-income rows by their
    #    imputed monthly_income and cap at the 99.5th percentile of
    #    observed positive-income rows; default remains False to preserve
    #    the original baseline behavior.
    rev_cap = df["revolving_utilization"].quantile(0.995)
    df["revolving_utilization"] = df["revolving_utilization"].clip(upper=rev_cap)

    if fix_debt_ratio:
        miss_pos_income = (df["income_missing_flag"] == 1) & (df["monthly_income"] > 0)
        df.loc[miss_pos_income, "debt_ratio"] = (
            df.loc[miss_pos_income, "debt_ratio"] / df.loc[miss_pos_income, "monthly_income"]
        )
        valid_mask = (df["income_missing_flag"] == 0) & (df["monthly_income"] > 0)
        debt_cap = df.loc[valid_mask, "debt_ratio"].quantile(0.995)
        df["debt_ratio"] = df["debt_ratio"].clip(upper=debt_cap)
    else:
        debt_cap = df["debt_ratio"].quantile(0.995)
        df["debt_ratio"] = df["debt_ratio"].clip(upper=debt_cap)

    n_end = len(df)
    print(f"[clean] rows: {n_start} -> {n_end} ({n_start - n_end} dropped)")
    return df.reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Clean raw credit risk dataset.")
    parser.add_argument(
        "--fix-debt-ratio",
        action="store_true",
        help="Rescale missing-income debt_ratio by imputed monthly_income and cap on observed positive-income 99.5th pct.",
    )
    args = parser.parse_args()

    df_raw = load_raw()
    df_clean = clean(df_raw, fix_debt_ratio=args.fix_debt_ratio)
    df_clean.to_csv(PROCESSED_PATH, index_label="applicant_id")
    print(f"[clean] wrote {PROCESSED_PATH} with shape {df_clean.shape}")
    print(df_clean.isna().sum().sum(), "missing values remaining")


if __name__ == "__main__":
    main()
