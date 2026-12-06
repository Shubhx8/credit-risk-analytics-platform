"""
build_sqlite.py — Credit Risk Analytics & Portfolio Assessment
---------------------------------------------------------------------
Loads the cleaned applicant dataset into SQLite (`applicants` table) and
executes all analytical SQL scripts in `sql/`, exporting results to
`reports/sql_outputs/`.
"""
from pathlib import Path
import sqlite3

import pandas as pd

CLEAN_PATH = Path("data/processed/credit_clean.csv")
DB_PATH = Path("data/processed/credit_risk.db")
SQL_DIR = Path("sql")
OUTPUT_DIR = Path("reports/sql_outputs")


def build_database(clean_path: Path = CLEAN_PATH, db_path: Path = DB_PATH) -> int:
    """Load cleaned CSV into the `applicants` table of the SQLite database."""
    df = pd.read_csv(clean_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        df.to_sql("applicants", conn, if_exists="replace", index=False)
    print(f"[sqlite] loaded {len(df):,} rows into {db_path} (table: applicants)")
    return len(df)


def run_sql_queries(
    db_path: Path = DB_PATH,
    sql_dir: Path = SQL_DIR,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, pd.DataFrame]:
    """Execute every .sql file in sql_dir against db_path and save CSV outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sql_files = sorted(sql_dir.glob("*.sql"))
    if not sql_files:
        raise FileNotFoundError(f"No .sql files found in {sql_dir}")

    results: dict[str, pd.DataFrame] = {}
    with sqlite3.connect(db_path) as conn:
        for sql_file in sql_files:
            query = sql_file.read_text(encoding="utf-8")
            df_out = pd.read_sql_query(query, conn)
            out_path = output_dir / f"{sql_file.stem}.csv"
            df_out.to_csv(out_path, index=False)
            results[sql_file.name] = df_out
            print(f"\n=== {sql_file.name} -> {out_path} ===")
            print(df_out.to_string(index=False))
    return results


def main():
    build_database()
    run_sql_queries()


if __name__ == "__main__":
    main()
