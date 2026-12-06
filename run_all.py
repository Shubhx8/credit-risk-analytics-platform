"""
run_all.py — Credit Risk Analytics & Portfolio Assessment
----------------------------------------------------------------
Orchestrates the full end-to-end analytics, modeling, scoring, monitoring,
export, and verification pipeline in dependency order, halting on error.
"""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

PIPELINE_STEPS = [
    ("Data cleaning", [sys.executable, "src/data_cleaning.py"]),
    ("SQLite DB & SQL analysis", [sys.executable, "src/build_sqlite.py"]),
    ("WOE / Information Value ranking", [sys.executable, "src/woe_scorecard.py"]),
    ("Model training & evaluation", [sys.executable, "src/modeling.py"]),
    ("Scorecard point conversion", [sys.executable, "src/scorecard_points.py"]),
    ("PSI stability monitoring", [sys.executable, "src/psi_monitoring.py"]),
    ("Test score-band deciles", [sys.executable, "src/score_bands.py"]),
    ("SHAP interpretability analysis", [sys.executable, "src/shap_analysis.py"]),
    ("Power BI CSV export", [sys.executable, "src/export_powerbi_tables.py"]),
    ("Pipeline sanity tests", [sys.executable, "-m", "pytest", "tests/", "-v"]),
]


def main() -> int:
    for idx, (label, cmd) in enumerate(PIPELINE_STEPS, start=1):
        print(f"\n[{idx}/{len(PIPELINE_STEPS)}] {label}: {' '.join(cmd)}", flush=True)
        result = subprocess.run(cmd, cwd=ROOT)
        if result.returncode != 0:
            print(
                f"\n[ERROR] Step {idx} ({label}) failed with exit code {result.returncode}. Stopping.",
                file=sys.stderr,
                flush=True,
            )
            return result.returncode
    print("\n[OK] Full pipeline completed successfully.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
