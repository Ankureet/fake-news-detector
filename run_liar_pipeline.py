"""
Runner Script for LIAR Dataset Loading and Preprocessing Pipeline.

Executes the end-to-end data preparation workflow for the LIAR benchmark:
1. Fixes random seeds for reproducibility.
2. Checks for or loads raw benchmark TSV files (train.tsv, valid.tsv, test.tsv).
3. Standardizes column names to the project's canonical schema.
4. Maps 6-class truthfulness ratings into binary labels (Fake=1, Real=0).
5. Cleans text and sanitizes metadata fields.
6. Audits missing values, exact duplicates, and near-duplicates.
7. Checks for verbatim data leakage between train and evaluation splits.
8. Saves preprocessed datasets to 'data/processed/liar/' as clean CSVs.
"""

import json
from pathlib import Path
import pandas as pd

from src.config import DEFAULT_RANDOM_SEED, TABLES_DIR
from src.data.liar_loader import LIARLoader
from src.utils.seed import fix_seed


def main():
    print("\n" + "=" * 70)
    print(" FAKE NEWS ROBUSTNESS FRAMEWORK: LIAR DATASET PREPARATION")
    print("=" * 70)

    # 1. Enforce deterministic seed
    seed = fix_seed(DEFAULT_RANDOM_SEED)
    print(f"[*] Reproducibility seed fixed to: {seed}")

    # 2. Initialize LIAR loader with standard 6-to-2 binary mapping
    # Fake (1): pants-fire, false, barely-true
    # Real (0): half-true, mostly-true, true
    loader = LIARLoader(mapping_mode="standard", lowercase_text=True)

    # 3. Execute loading, normalization, duplicate audit, and export
    splits, summary = loader.run_pipeline(save=True, audit_dups=True)

    # 4. Display Split Statistics
    print("\n" + "-" * 70)
    print(" SUMMARY STATISTICS BY SPLIT")
    print("-" * 70)
    summary_rows = []
    for split_name, stats in summary["splits"].items():
        summary_rows.append({
            "Split": split_name.upper(),
            "Total Records": stats["records"],
            "Fake (1)": stats["fake_count (1)"],
            "Real (0)": stats["real_count (0)"],
            "Fake Prevalence": f"{stats['fake_prevalence'] * 100:.1f}%",
            "Unique Speakers": stats["unique_speakers"],
        })
    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False))

    # 5. Display Overall Class Balance
    dist = summary["overall_class_distribution"]
    print("\n" + "-" * 70)
    print(" OVERALL CLASS BALANCE")
    print("-" * 70)
    print(f"Total Statements : {dist['total']}")
    print(f"Fake (1)         : {dist['fake']} ({dist['fake_percentage']}%)")
    print(f"Real (0)         : {dist['real']} ({dist['real_percentage']}%)")

    # 6. Display Duplicate & Data Leakage Audit Findings
    dup_audit = summary.get("duplicate_audit", {})
    print("\n" + "-" * 70)
    print(" DUPLICATE & LEAKAGE AUDIT")
    print("-" * 70)

    for split_name in ["train", "valid", "test"]:
        if split_name in dup_audit.get("exact_duplicates", {}):
            exact = dup_audit["exact_duplicates"][split_name]
            near = dup_audit["near_duplicates"][split_name]
            print(
                f"[{split_name.upper()}] "
                f"Exact duplicate rows: {exact['total_duplicate_rows']} (redundant: {exact['redundant_records']}) | "
                f"Near-duplicate pairs: {near['pairs_found']}"
            )

    cross_leak = dup_audit.get("cross_split_leakage", {})
    overlap_count = cross_leak.get("train_eval_verbatim_overlap_count", 0)
    print(f"\n[LEAKAGE CHECK] Verbatim overlap between train and valid/test: {overlap_count} statements")
    if overlap_count > 0:
        print(f"  Overlap statement IDs flagged: {cross_leak.get('overlapping_eval_ids', [])}")
    else:
        print("  ✓ Zero cross-split leakage detected.")

    # 7. Print Sample Processed Records
    print("\n" + "-" * 70)
    print(" SAMPLE PROCESSED RECORDS (Train Split)")
    print("-" * 70)
    sample_df = splits["train"][["id", "label", "original_label", "speaker", "party", "text"]].head(3)
    for idx, row in sample_df.iterrows():
        print(f"\nRecord ID   : {row['id']}")
        print(f"Binary Label: {row['label']} (Original: '{row['original_label']}')")
        print(f"Speaker     : {row['speaker']} (Party: {row['party']})")
        print(f"Text        : \"{row['text']}\"")

    # 8. Save Summary Table to Disk
    summary_path = TABLES_DIR / "liar_preprocessing_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\n[+] Split summary table saved to: {summary_path}")

    # Save complete JSON audit report
    json_path = TABLES_DIR / "liar_audit_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[+] Full audit report saved to: {json_path}")
    print("\n" + "=" * 70)
    print(" PIPELINE FINISHED SUCCESSFULLY")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
