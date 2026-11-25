"""
Master Runner Script for Preprocessing and Dataset Quality & Bias Audit.

Orchestrates:
1. Verifying data availability (calling data_io if needed).
2. Part A: Text Preprocessing (NFKC normalization, URL/mention substitution).
3. Part B: Quality & Bias Audit (8 scientific checks: duplicates, MinHash, Gini, Chi2, JSD, PMI).
4. Part C: Exporting JSON/CSV audit tables, graphs, and Markdown summary report.
"""

import sys
from pathlib import Path
import pandas as pd

from src.config import (
    DATASETS_PROCESSED_DIR,
    DATASETS_CLEANED_DIR,
    RESULTS_AUDIT_DIR,
    RESULTS_GRAPHS_DIR,
)
from src.preprocessing import run_preprocessing
from src.audit import run_quality_audit


def main():
    print("\n" + "=" * 80)
    print(" FAKE NEWS ROBUSTNESS FRAMEWORK: PREPROCESSING & QUALITY AUDIT PIPELINE")
    print("=" * 80)

    # 1. Check if processed splits exist
    processed_train = DATASETS_PROCESSED_DIR / "train.csv"
    if not processed_train.exists():
        print(f"[*] Processed dataset not found in {DATASETS_PROCESSED_DIR}. Checking raw data...")
        try:
            from src.data_io import load_liar_dataset, save_processed_dataset, display_dataset_diagnostics
            splits = load_liar_dataset()
            display_dataset_diagnostics(splits)
            save_processed_dataset(splits)
        except Exception as e:
            print(f"\n[FATAL ERROR] Could not initialize raw dataset: {e}\n", file=sys.stderr)
            sys.exit(1)

    # 2. Run Preprocessing (Part A)
    print("\n>>> STEP 1: PREPROCESSING (Unicode NFKC, Whitespace, [URL], [USER])")
    cleaned_splits, saved_paths = run_preprocessing()

    # 3. Run Quality Audit (Part B & C)
    print(">>> STEP 2: QUALITY & BIAS AUDIT (Duplicates, MinHash, Gini, Chi2, JSD, PMI)")
    run_quality_audit()

    # 4. Display Quick Summary Dashboard
    print("=" * 80)
    print(" PIPELINE EXECUTION SUMMARY & ARTIFACT DIRECTORIES")
    print("=" * 80)
    print(f" Cleaned Datasets : {DATASETS_CLEANED_DIR.resolve()}")
    print(f" Audit Reports    : {RESULTS_AUDIT_DIR.resolve()}")
    print(f" Visual Charts    : {RESULTS_GRAPHS_DIR.resolve()}")
    print("-" * 80)

    # Print top findings if summary report was generated
    summary_report = RESULTS_AUDIT_DIR / "audit_summary_report.md"
    if summary_report.exists():
        print(f"[✓] Executive summary report available at: {summary_report.name}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
