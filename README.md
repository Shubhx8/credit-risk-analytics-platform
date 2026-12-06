# Credit Risk Analytics & Portfolio Assessment

**Repository**: `credit-risk-analytics-platform`

An educational and portfolio consumer credit risk analytics project built on the historical 150,000-record **"Give Me Some Credit"** Kaggle dataset. The project integrates reproducible data hygiene, SQLite-backed cohort risk queries, Weight-of-Evidence (WOE) / Information Value (IV) feature engineering, an interpretable Logistic Regression scorecard scaled to Base 600 / 20 PDO, an XGBoost challenger benchmark with TreeSHAP explainability, Population Stability Index (PSI) split monitoring, out-of-sample decile validation, Power BI data exports, and a static HTML portfolio dashboard.

---

## 1. Business Problem

Consumer lending portfolios incur material credit losses when underwriting models fail to separate high-risk borrowers from creditworthy applicants—or when complex models cannot be explained to risk committees, auditors, and regulators. Risk analysts must answer three operational questions simultaneously:

1. **Portfolio Risk Concentration**: Which demographic, income, utilization, and delinquency cohorts drive the majority of serious defaults (`90+` days past due within 24 months)?
2. **Interpretable Underwriting Scoring**: Can an auditable, point-based scorecard achieve strong rank-ordering without sacrificing excessive predictive discrimination relative to a nonlinear machine-learning benchmark?
3. **Model Governance & Monitoring**: Are feature transformations leak-free, do score bands separate default risk monotonically out of sample, and what data-quality or validation gaps prevent immediate production deployment?

---

## 2. Dataset & Its Limitations

- **Source**: Kaggle [*"Give Me Some Credit"*](https://www.kaggle.com/c/GiveMeSomeCredit) (`data/raw/cs-training.csv`, `150,000` raw records, `10` borrower financial/delinquency attributes, binary target `SeriousDlqin2yrs` mapped to `default_flag`).
- **Portfolio Base Rate**: After cleaning (`149,390` records), `10,009` applicants experienced serious delinquency (**`6.70%`** default rate; `93.30%` non-default), making raw accuracy misleading and requiring rank-order discrimination metrics (`AUC-ROC`, `Gini`, `KS`) and decile lift analysis.
- **Data Redistribution**: Raw and applicant-level CSVs (`cs-training.csv`, `credit_clean.csv`, `test_predictions.csv`, `credit_risk.db`, `powerbi/applicants_fact_table.csv`) are excluded via `.gitignore`. To reproduce locally, download `cs-training.csv` from Kaggle and place it at `data/raw/cs-training.csv`.
- **Structural Limitations**:
  - **No application timestamp**: Prevents true out-of-time (OOT) vintage validation or macro-cycle stress testing.
  - **2011 US historical snapshot**: Reflects historical consumer-credit behavior rather than current macro/underwriting regimes.
  - **Missing-income `DebtRatio` scale artifact**: When `MonthlyIncome` is missing (`19.82%` raw) or `0`, `DebtRatio` captures unscaled monthly dollar obligations (`median 1,198.00`) rather than a true ratio (`median 0.2926` when `income > 0`).
  - **No protected-class fairness audit**: `age` is a strong predictor (`IV = 0.258`), requiring disparate-impact review prior to regulated deployment.

---

## 3. Project Architecture

```text
data/raw/cs-training.csv (150,000 raw applicant rows — local, gitignored)
   │
   ▼  src/data_cleaning.py
data/processed/credit_clean.csv (149,390 clean rows — local, gitignored)
   ├──► src/build_sqlite.py ──► data/processed/credit_risk.db (applicants) + reports/sql_outputs/*.csv
   ├──► src/woe_scorecard.py ──► reports/information_value_ranking.csv
   └──► src/modeling.py (75% train n=112,042 / 25% stratified test n=37,348)
           ├──► reports/logreg_model.joblib + reports/woe_maps.json + reports/xgb_model.joblib
           ├──► reports/model_performance.json + data/processed/test_predictions.csv
           ├──► src/scorecard_points.py ──► reports/scorecard_points_table.csv
           ├──► src/psi_monitoring.py   ──► reports/psi_report.csv
           ├──► src/score_bands.py      ──► reports/score_band_deciles_test.csv
           ├──► src/shap_analysis.py    ──► reports/figures/shap_*.png + shap_feature_importance.csv
           └──► src/export_powerbi_tables.py ──► powerbi/*.csv
```

All stages are orchestrated sequentially by [`run_all.py`](run_all.py) (halting immediately on any non-zero exit code) and checked by [`tests/test_pipeline.py`](tests/test_pipeline.py).

---

## 4. Data Cleaning & Validation (`src/data_cleaning.py`)

Every anomaly in the raw dataset is handled explicitly rather than dropped silently:

| Data Quality Issue | Raw Rows Affected | Default Handling |
|---|---:|---|
| Exact duplicate records | 609 | Removed via `drop_duplicates()` |
| Invalid `age == 0` record | 1 | Removed (`age > 0`) |
| Sentinel codes `96`/`98` in delinquency counts | 269 (225 post-dedup) | Capped at 99.5th percentile of genuine counts |
| Missing `MonthlyIncome` | 29,731 (19.82%) | Imputed with median by `age_decade × has_dependents`; tracked via `income_missing_flag` |
| Missing `NumberOfDependents` | 3,924 (2.62%) | Imputed as `0`; tracked via `dependents_missing_flag` |
| Extreme `revolving_utilization` & `debt_ratio` outliers | Tail rows | Capped at 99.5th percentile (`debt_ratio` max `6,191.055`, mean `326.56`) |

- **Verified post-cleaning count**: `150,000 -> 149,390` rows (`610` dropped), `0` missing values remaining.
- **Opt-in `debt_ratio` rescaling (`--fix-debt-ratio`)**: Preserves default baseline reproducibility while offering an explicit CLI flag that converts missing-income `debt_ratio` entries via `debt_ratio / imputed_monthly_income` and caps at the 99.5th percentile of observed positive-income rows (`15.8717`). Enabling `--fix-debt-ratio` reduces `debt_ratio > 1` rows from `23.52%` to `5.59%` (`mean 0.5789`), changes `debt_ratio` IV from `0.0735` to `0.0585`, improves Logistic AUC from `0.8584` to `0.8591`, and shifts XGBoost AUC from `0.8681` to `0.8674`.

---

## 5. Exploratory Data Analysis (`notebooks/eda.ipynb`) & SQL Portfolio Analysis (`sql/` + `src/build_sqlite.py`)

Exploratory analysis in [`notebooks/eda.ipynb`](notebooks/eda.ipynb) examines class imbalance (`6.70%` default rate), default progression by age and revolving utilization, feature multicollinearity (confirming strong inter-correlation among the three delinquency-count variables), and Information Value rankings, generating 5 baseline figures in `reports/figures/` (`target_distribution.png`, `default_by_age.png`, `default_by_utilization.png`, `correlation_heatmap.png`, `information_value_ranking.png`).

[`src/build_sqlite.py`](src/build_sqlite.py) loads `data/processed/credit_clean.csv` into table `applicants` in `data/processed/credit_risk.db` and executes 5 analytical SQL scripts (CTEs, scalar subqueries, `NTILE(5)`, `RANK()`), persisting results to `reports/sql_outputs/`:

1. [`sql/01_default_rate_by_age_bracket.sql`](sql/01_default_rate_by_age_bracket.sql): Default rate declines steadily from **11.92%** (`18-29`) to **2.34%** (`70+`).
2. [`sql/02_default_rate_by_income_quintile.sql`](sql/02_default_rate_by_income_quintile.sql): Lowest income quintile (`Q1`) defaults at **9.52%** vs. **4.63%** for the top quintile (`Q5`).
3. [`sql/03_highest_risk_segments_ranked.sql`](sql/03_highest_risk_segments_ranked.sql): Among segments with `n >= 500`, `30-39` borrowers with high revolving utilization (`>= 0.7`) exhibit the highest default rate (**23.12%**, `1,580 / 6,834`).
4. [`sql/04_delinquency_history_vs_default.sql`](sql/04_delinquency_history_vs_default.sql): Borrowers with `3+` prior late events default at **45.05%** (**6.72x** portfolio lift) vs. **15.26%** for `1-2` late events and **2.74%** for `no prior delinquency`.
5. [`sql/05_portfolio_summary_kpis.sql`](sql/05_portfolio_summary_kpis.sql): Portfolio totals (`149,390` applicants, `10,009` defaults, `6.70%` default rate, avg age `52.3`, avg monthly income `$6,380`, avg utilization `0.322`, `8,283` applicants with 90+ day late history).

---

## 6. Risk Drivers & WOE / Information Value (`src/woe_scorecard.py`)

Using Laplace smoothing (`+0.5`), $\text{WOE}_i = \ln(\%\text{good}_i / \%\text{bad}_i)$ maps each bin onto a log-odds scale where positive WOE indicates lower default risk. Because the delinquency-count features are 94–95% zero-valued (collapsing naive quantile bins to `IV = 0`), `CUSTOM_BIN_EDGES` enforces discrete business bins (`0 / 1 / 2 / 3+`) on count columns and 10-quantile bins on continuous features.

| Feature | Information Value | Bins | Industry Band |
|---|---:|---:|---|
| `revolving_utilization` | 1.118 | 10 | Behavioral strong signal (check for leakage) |
| `late_90_plus_count` | 0.879 | 4 | Behavioral strong signal (check for leakage) |
| `late_30_59_count` | 0.753 | 4 | Behavioral strong signal (check for leakage) |
| `late_60_89_count` | 0.599 | 3 | Behavioral strong signal (check for leakage) |
| `age` | 0.258 | 10 | Medium predictor |
| `debt_ratio` | 0.074 | 10 | Weak predictor |
| `monthly_income` | 0.072 | 10 | Weak predictor |
| `open_credit_lines` | 0.071 | 10 | Weak predictor |
| `real_estate_loans` | 0.057 | 4 | Weak predictor |
| `dependents` | 0.033 | 4 | Weak predictor |

---

## 7. Credit Scorecard Methodology (`src/modeling.py` & `src/scorecard_points.py`)

- **Leak-Free Training Split**: Stratified `75%` train (`112,042` rows) / `25%` test (`37,348` rows, `2,502` defaults) with `random_state=42`. WOE bin edges (`reports/woe_maps.json`) are fit **exclusively on training data** and applied to test/inference data via `map_feature_to_woe()` with nearest-bin boundary fallback (`0` test rows affected on the current split).
- **Primary Model**: `LogisticRegression(max_iter=1000)` on the 10 WOE features.
- **Point-Score Scaling (`src/scorecard_points.py`)**:
  $$\text{Score} = \text{Offset} + \text{Factor} \times \ln\left(\frac{P(\text{good})}{P(\text{bad})}\right), \quad \text{Factor} = \frac{\text{PDO}}{\ln(2)}, \quad \text{Offset} = \text{BaseScore} - \text{Factor}\cdot\ln(\text{BaseOdds})$$
  With `BaseScore = 600` at `50:1` good-to-bad odds and `PDO = 20`: `Factor = 28.8539`, `Offset = 487.1229`, `Base Points = 562.32` (`56.23` allocated per feature). Continuous point scores invert back to `logreg_score` with max absolute error `5.55e-16`; the rounded 69-bin table (`reports/scorecard_points_table.csv`) achieves `r = 0.999809` (`AUC = 0.8583`).
- **Challenger Model**: `XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, eval_metric="auc", scale_pos_weight=13.93, random_state=42)` on the 10 raw cleaned features, explained globally and locally via `shap.TreeExplainer` (`src/shap_analysis.py`).

---

## 8. Risk Segmentation & Default Analysis (`src/score_bands.py`)

Out-of-sample score-band evaluation on the **held-out test set only** (`n = 37,348`, `6.70%` test default rate, `reports/score_band_deciles_test.csv`):

| Score Decile | Score Range | Applicants | Defaults | Default Rate | Cumulative Defaults Captured | Lift vs. Test Avg |
|---:|---|---:|---:|---:|---:|---:|
| 1 (Highest Risk) | 410.8 – 538.9 | 3,735 | 1,376 | **36.84%** | 55.00% | **5.50x** |
| 2 | 538.9 – 557.3 | 3,735 | 429 | **11.49%** | 72.14% | 1.72x |
| 3 | 557.3 – 570.6 | 3,735 | 228 | 6.10% | 81.25% | 0.91x |
| 4 | 570.6 – 582.0 | 3,734 | 168 | 4.50% | 87.97% | 0.67x |
| 5 | 582.0 – 591.7 | 3,735 | 110 | 2.95% | 92.37% | 0.44x |
| 6 | 591.7 – 598.7 | 3,735 | 66 | 1.77% | 95.00% | 0.26x |
| 7 | 598.7 – 605.2 | 3,734 | 35 | 0.94% | 96.40% | 0.14x |
| 8 | 605.2 – 611.5 | 3,736 | 39 | 1.04% | 97.96% | 0.16x |
| 9 | 611.5 – 618.6 | 3,734 | 27 | 0.72% | 99.04% | 0.11x |
| 10 (Lowest Risk) | 618.6 – 636.1 | 3,735 | 24 | **0.64%** | 100.00% | 0.10x |

---

## 9. Model Validation, PSI & Explainability

- **Held-Out Discrimination (`reports/model_performance.json`)**:

| Model | AUC-ROC | Gini (`2*AUC - 1`) | KS Statistic |
|---|---:|---:|---:|
| Logistic Regression (WOE Scorecard) | **0.8584** | **0.7169** | **0.5651** |
| XGBoost Challenger | **0.8681** | **0.7362** | **0.5888** |

- **Population Stability Index (`src/psi_monitoring.py`, `reports/psi_report.csv`)**: All 10 features (`0.000007–0.000549`) and the final scorecard score (`0.001046`) sit well below `0.10` between train and test splits. *Note: Without application timestamps, this confirms random split balance rather than out-of-time stability.*
- **TreeSHAP Alignment (`reports/shap_feature_importance.csv`)**: Top mean `|SHAP|` drivers on XGBoost (`revolving_utilization` `0.859`, `late_30_59_count` `0.370`, `late_90_plus_count` `0.317`, `age` `0.242`) align closely with WOE IV rankings.
- **Portfolio Validation Documentation & Automated Tests**: A 5-page educational MRM-style validation note is stored at `reports/model_validation_note.docx` (portfolio self-review, not an independent institutional audit), and `tests/test_pipeline.py` runs `10` pipeline sanity checks (`10 passed`).

---

## 10. Dashboard & Power BI Reporting

- **Executive HTML Dashboard (`dashboard/credit_risk_dashboard.html`)**: Static single-page portfolio dashboard displaying the default-rate gauge, model metrics, demographic/income risk bars, SQL high-risk segments, prior-delinquency lift, TreeSHAP feature importance, and test-set scorecard deciles. *(Loads `Chart.js 4.4.1` and Google Fonts from external CDNs; offline fallback banner displays KPIs and segment table.)*
- **Power BI Export Layer (`powerbi/`)**: `src/export_powerbi_tables.py` exports `7` public-safe aggregate summary CSVs (`powerbi/summary_*.csv`) plus a local-only applicant fact table (`powerbi/applicants_fact_table.csv`, gitignored) documented in `powerbi/README.md`. *Note: No `.pbix` workbook has been built or published yet.*

---

## 11. How to Execute the Pipeline

```bash
# 1. Create virtual environment and install dependencies
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate
pip install -r requirements.txt

# 2. Place Kaggle cs-training.csv in data/raw/cs-training.csv, then run end-to-end:
python run_all.py
```

Individual stage commands:
```bash
python src/data_cleaning.py          # -> data/processed/credit_clean.csv (optional: --fix-debt-ratio)
python src/build_sqlite.py           # -> data/processed/credit_risk.db + reports/sql_outputs/
python src/woe_scorecard.py          # -> reports/information_value_ranking.csv
python src/modeling.py               # -> models, woe_maps.json, metrics, test_predictions.csv
python src/scorecard_points.py       # -> reports/scorecard_points_table.csv
python src/psi_monitoring.py         # -> reports/psi_report.csv
python src/score_bands.py            # -> reports/score_band_deciles_test.csv
python src/shap_analysis.py          # -> reports/figures/shap_*.png + shap_feature_importance.csv
python src/export_powerbi_tables.py  # -> powerbi/*.csv
python -m pytest tests/ -v           # -> 10 automated pipeline checks
```

---

## 12. Key Business Findings

1. **Prior delinquency dominates default risk**: Borrowers with `3+` prior late events default at **45.05%** (`6.72x` portfolio average) vs. **2.74%** for clean-history borrowers.
2. **Revolving utilization compounds demographic risk**: Applicants aged `30–39` with utilization `>= 0.7` default at **23.12%** (`3.45x` portfolio average); utilization ranks `#1` in both IV (`1.118`) and TreeSHAP (`0.859`).
3. **Strong risk concentration in the worst score decile**: The bottom 10% of scorecard scores (`Decile 1`, `410.8–538.9`) captures **55.00%** of all held-out test defaults (`36.84%` default rate vs. `0.64%` in `Decile 10`).
4. **Modest interpretability-vs-accuracy tradeoff**: The transparent WOE Logistic Scorecard (`AUC 0.8584`) gives up only `0.0097` AUC to XGBoost (`AUC 0.8681`), illustrating why interpretable linear scorecards remain widely used in credit risk modeling.

---

## 13. Baseline Implementation vs. Enhancements Completed

To keep authorship and contributions transparent:
- **Existing Baseline Foundation**: Core cleaning (`src/data_cleaning.py`), WOE/IV binning (`src/woe_scorecard.py`), Logistic WOE & XGBoost modeling (`src/modeling.py`), TreeSHAP analysis (`src/shap_analysis.py`), Power BI CSV export (`src/export_powerbi_tables.py`), the 5 SQL queries (`sql/01..05.sql`), `notebooks/eda.ipynb`, and the 10-test suite (`tests/test_pipeline.py`).
- **Enhancements, Fixes & Deliverables Completed in This Workspace**:
  - **SQLite Automation (`src/build_sqlite.py`) & Pipeline Orchestration (`run_all.py`)**: Automated loading `credit_clean.csv` into SQLite (`applicants`) and exporting all 5 SQL reports (`reports/sql_outputs/`), plus deterministic 10-step execution.
  - **`debt_ratio` Anomaly Investigation & Opt-In Flag (`src/data_cleaning.py --fix-debt-ratio`)**: Diagnosed missing/zero-income dollar obligations (`23.52% > 1`, mean `326.56`) and added an opt-in rescaling flag without breaking baseline metrics.
  - **Nearest-Bin WOE Fallback (`src/modeling.py`)**: Replaced the hardcoded first-bin fallback with `map_feature_to_woe()` for out-of-range tail values.
  - **Risk-Industry Extensions**: Added Base-600/20-PDO point conversion (`src/scorecard_points.py`), train/test split PSI monitoring (`src/psi_monitoring.py`), and held-out test decile score-band tables (`src/score_bands.py`).
  - **Dashboard, Data Safety & Documentation**: Redesigned `dashboard/credit_risk_dashboard.html` with the test-decile chart, hardened `.gitignore` to exclude all applicant-level datasets, and authored technical/acceptance verification reports.

---

## 14. Limitations & Responsible-Use Considerations

- **Educational / Portfolio Scope Only**: This repository is an educational and portfolio analytics project based on a historical 2011 Kaggle dataset; it is **not** a production lending system, **not** regulatory-approved, and has **not** undergone independent institutional validation or bank deployment.
- **Unimplemented Deployment & BI Artifacts**: No Power BI `.pbix` report exists yet (only flat CSV exports and setup documentation in `powerbi/`), and no live prediction API or deployed web application exists.
- **No Temporal Validation & Uncalibrated XGBoost Scores**: The dataset lacks application timestamps (so PSI reflects random train/test split balance rather than historical out-of-time drift), and XGBoost probabilities are uncalibrated due to `scale_pos_weight = 13.93`.
- **Fair Lending**: `age` is used directly in the model and would require formal disparate-impact and regulatory review in any real-world lending context.
- **Test Coverage Scope**: Existing `pytest` checks cover cleaning invariants, WOE directionality, performance floors, and Power BI exports; dedicated unit tests for `scorecard_points.py`, `psi_monitoring.py`, `score_bands.py`, and `build_sqlite.py` remain future work.
- **License**: Source code is distributed under [LICENSE](LICENSE) (MIT License with modified attribution notice omitting the original developer's personal notice per written authorization); Kaggle dataset files are excluded from Git and remain subject to Kaggle's competition terms.
