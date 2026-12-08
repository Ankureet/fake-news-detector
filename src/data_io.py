"""
LIAR Dataset I/O and Loading Module.

Loads the three official LIAR benchmark TSV files (train.tsv, valid.tsv, test.tsv),
assigns standard 14-column headers, handles missing values safely, maps the six original
truthfulness ratings to binary labels (fake=1, real=0), preserves original labels,
displays dataset diagnostics (shape, columns, class distributions, missing values),
and saves the processed datasets to 'datasets/processed/'.
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd

# -----------------------------------------------------------------------------
# LIAR Benchmark Specification
# -----------------------------------------------------------------------------
# Standard 14 tab-separated columns in raw benchmark (Wang, ACL 2017)
LIAR_COLUMNS: List[str] = [
    "id",
    "label",
    "statement",
    "subject",
    "speaker",
    "speaker_job",
    "state_info",
    "party_affiliation",
    "barely_true_counts",
    "false_counts",
    "half_true_counts",
    "mostly_true_counts",
    "pants_on_fire_counts",
    "context",
]

# Binary mapping:
# Fake (1): pants-fire, false, barely-true
# Real (0): half-true, mostly-true, true
BINARY_LABEL_MAPPING: Dict[str, int] = {
    "pants-fire": 1,
    "false": 1,
    "barely-true": 1,
    "half-true": 0,
    "mostly-true": 0,
    "true": 0,
}

# Default directory locations
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "datasets" / "raw" / "liar"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"

# Fallback directory check (in case user placed them in data/raw/liar)
FALLBACK_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "liar"


def resolve_raw_directory(raw_dir: Optional[Path] = None) -> Path:
    """
    Finds the directory containing raw LIAR TSV files.
    Checks user-specified path, default path, and fallback path.

    Args:
        raw_dir: Optional custom path to raw directory.

    Returns:
        Path to existing raw directory.

    Raises:
        FileNotFoundError: If the directory or required TSV files are missing.
    """
    if raw_dir is not None:
        candidates = [Path(raw_dir)]
    else:
        candidates = [DEFAULT_RAW_DIR, FALLBACK_RAW_DIR]

    for candidate in candidates:
        if candidate.exists():
            # Check if at least one expected file exists
            if (candidate / "train.tsv").exists():
                return candidate

    # If missing, provide clear instructions without fabricating data
    primary_dir = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW_DIR
    if raw_dir is None:
        primary_dir.mkdir(parents=True, exist_ok=True)
    error_message = (
        "\n" + "=" * 70 + "\n"
        "[ERROR] Raw LIAR dataset files were not found!\n"
        "=" * 70 + "\n"
        f"Expected location:\n"
        f"  {primary_dir.resolve()}\n\n"
        "Required files:\n"
        "  1. train.tsv\n"
        "  2. valid.tsv\n"
        "  3. test.tsv\n\n"
        "How to obtain the official dataset:\n"
        "  Option A: Download the benchmark zip directly from William Wang's page:\n"
        "            https://www.cs.ucsb.edu/~william/data/liar_dataset.zip\n"
        "            Unzip and copy 'train.tsv', 'valid.tsv', and 'test.tsv' to:\n"
        f"            {primary_dir.resolve()}\n\n"
        "  Option B: Download the raw files from GitHub:\n"
        "            https://raw.githubusercontent.com/thiagorainmaker92/liar-dataset/master/train.tsv\n"
        "            https://raw.githubusercontent.com/thiagorainmaker92/liar-dataset/master/valid.tsv\n"
        "            https://raw.githubusercontent.com/thiagorainmaker92/liar-dataset/master/test.tsv\n"
        "=" * 70
    )
    raise FileNotFoundError(error_message)


def load_single_split(file_path: Path, split_name: str) -> pd.DataFrame:
    """
    Loads a single LIAR TSV file, assigns standard column names,
    handles missing values safely, and performs binary label conversion.

    Args:
        file_path: Path to the .tsv file.
        split_name: Name of the split ('train', 'valid', or 'test').

    Returns:
        Processed Pandas DataFrame with standard columns and binary labels.
    """
    if not file_path.exists():
        raise FileNotFoundError(
            f"Split file '{file_path.name}' is missing at: {file_path.resolve()}"
        )

    # 1. Load TSV using pandas with standard 14 column names
    # quoting=3 (csv.QUOTE_NONE) prevents parsing breaks on unescaped internal quotes
    df = pd.read_csv(
        file_path,
        sep="\t",
        header=None,
        names=LIAR_COLUMNS,
        quoting=3,
        dtype=str,
        on_bad_lines="skip",
    )

    initial_count = len(df)

    # 2. Handle missing statements safely: drop records where text is null or blank
    df = df[df["statement"].notna()].copy()
    df["statement"] = df["statement"].astype(str).str.strip()
    df = df[df["statement"] != ""].copy()
    dropped_missing_text = initial_count - len(df)
    if dropped_missing_text > 0:
        print(f"[{split_name.upper()}] Note: Dropped {dropped_missing_text} row(s) with missing statement text.")

    # 3. Preserve original six-class labels in a separate column
    df["original_label"] = df["label"].astype(str).str.strip().str.lower()

    # 4. Convert six-class labels to binary (fake = 1, real = 0)
    df["label"] = df["original_label"].map(BINARY_LABEL_MAPPING)

    # Validate that all labels were mapped successfully
    if df["label"].isna().any():
        unmapped_mask = df["label"].isna()
        unmapped_count = int(unmapped_mask.sum())
        unmapped_examples = df.loc[unmapped_mask, "original_label"].unique()
        print(
            f"[{split_name.upper()}] Warning: Dropped {unmapped_count} row(s) with unrecognized labels: {unmapped_examples}"
        )
        df = df[~unmapped_mask].copy()

    df["label"] = df["label"].astype(int)

    # 5. Handle missing values in non-critical metadata columns safely
    # Speaker, job, state, party, context, subject
    metadata_cols = ["speaker", "speaker_job", "state_info", "party_affiliation", "context", "subject"]
    for col in metadata_cols:
        if col in df.columns:
            # Strip whitespace and replace 'nan', 'none', 'unknown' with 'unknown' or empty
            df[col] = df[col].fillna("unknown").astype(str).str.strip()
            df[col] = df[col].replace({"nan": "unknown", "None": "unknown", "": "unknown"})

    # Historical credit count columns: convert to numeric, fill missing with 0
    count_cols = [
        "barely_true_counts",
        "false_counts",
        "half_true_counts",
        "mostly_true_counts",
        "pants_on_fire_counts",
    ]
    for col in count_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    # Add split tracking column
    df["split"] = split_name

    return df.reset_index(drop=True)


def load_liar_dataset(raw_dir: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    """
    Loads all three splits (train, valid, test) of the LIAR dataset.

    Args:
        raw_dir: Optional custom path where TSV files are stored.

    Returns:
        Dictionary mapping split names ('train', 'valid', 'test') to DataFrames.
    """
    resolved_dir = resolve_raw_directory(raw_dir)
    print(f"\n[+] Loading raw LIAR dataset from: {resolved_dir.resolve()}")

    splits = {}
    for split_name in ["train", "valid", "test"]:
        file_path = resolved_dir / f"{split_name}.tsv"
        splits[split_name] = load_single_split(file_path, split_name)

    return splits


def display_dataset_diagnostics(splits: Dict[str, pd.DataFrame]) -> None:
    """
    Displays dataset shape, column names, class distribution,
    and missing-value counts for all splits in a clean format.

    Args:
        splits: Dictionary of loaded split DataFrames.
    """
    print("\n" + "=" * 75)
    print(" LIAR DATASET DIAGNOSTICS & SUMMARY")
    print("=" * 75)

    for split_name, df in splits.items():
        print(f"\n--- Split: {split_name.upper()} ---")
        print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
        print(f"Columns: {list(df.columns)}")

        # Class distribution
        total = len(df)
        fake_count = int((df["label"] == 1).sum())
        real_count = int((df["label"] == 0).sum())
        fake_pct = (fake_count / total * 100) if total > 0 else 0.0
        real_pct = (real_count / total * 100) if total > 0 else 0.0

        print("\nClass Distribution (Binary):")
        print(f"  Fake (1) : {fake_count:>6} ({fake_pct:>5.1f}%) [pants-fire, false, barely-true]")
        print(f"  Real (0) : {real_count:>6} ({real_pct:>5.1f}%) [half-true, mostly-true, true]")

        print("\nOriginal 6-Class Label Breakdown:")
        orig_counts = df["original_label"].value_counts()
        for label_name, count in orig_counts.items():
            mapped_binary = BINARY_LABEL_MAPPING.get(label_name, "N/A")
            print(f"  {label_name:<12} : {count:>5} -> Binary {mapped_binary}")

        # Missing values
        print("\nMissing Values Count per Column:")
        missing_series = df.isna().sum()
        has_missing = False
        for col, count in missing_series.items():
            if count > 0:
                print(f"  {col:<22} : {count} missing")
                has_missing = True
        if not has_missing:
            print("  All columns have 0 NaN values (missing metadata safely handled).")


def save_processed_dataset(
    splits: Dict[str, pd.DataFrame],
    output_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    """
    Saves the processed DataFrames as CSV files in the processed directory.

    Args:
        splits: Dictionary of split DataFrames.
        output_dir: Target output directory. Defaults to 'datasets/processed/'.

    Returns:
        Dictionary mapping split names to saved CSV file paths.
    """
    target_dir = Path(output_dir) if output_dir is not None else DEFAULT_PROCESSED_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = {}
    print(f"\n[+] Saving processed datasets to: {target_dir.resolve()}")
    for split_name, df in splits.items():
        file_path = target_dir / f"{split_name}.csv"
        df.to_csv(file_path, index=False, encoding="utf-8")
        saved_paths[split_name] = file_path
        print(f"  Saved {split_name}.csv ({len(df)} records)")

    return saved_paths


def main() -> None:
    """CLI execution entrypoint."""
    try:
        splits = load_liar_dataset()
        display_dataset_diagnostics(splits)
        save_processed_dataset(splits)
        print("\n[✓] LIAR dataset loading and preparation completed successfully.\n")
    except FileNotFoundError as fnf_err:
        print(fnf_err, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
