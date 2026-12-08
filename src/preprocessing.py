"""
Text Preprocessing Module for LIAR Dataset.

Implements text normalization for the robustness framework:
1. Reads processed LIAR splits from 'datasets/processed/'.
2. Applies Unicode NFKC normalization.
3. Collapses redundant whitespace and newlines.
4. Standardizes URLs into '[URL]' placeholders.
5. Standardizes user mentions into '[USER]' placeholders.
6. Preserves both the unaltered original text ('statement') and the normalized
   text ('cleaned_statement').
7. Preserves all labels, original classes, and metadata without word removal.
8. Saves the cleaned splits into 'datasets/cleaned/'.
"""

import re
import sys
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DATASETS_PROCESSED_DIR,
    DATASETS_CLEANED_DIR,
    DEFAULT_RANDOM_SEED,
)
from src.utils.seed import fix_seed

# Regular expressions for URL, social media handle, and negation-contraction normalization
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+|bit\.ly/\S+", re.IGNORECASE)
USER_MENTION_PATTERN = re.compile(r"(?<=^|(?<=\s))@[A-Za-z0-9_]+(?=\s|$|[.,!?;:])")
_NEGATION_CONTRACTIONS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\bcan't\b", re.IGNORECASE), "cannot"),
    (re.compile(r"\bwon't\b", re.IGNORECASE), "will not"),
    (re.compile(r"\bdidn't\b", re.IGNORECASE), "did not"),
    (re.compile(r"\bdoesn't\b", re.IGNORECASE), "does not"),
    (re.compile(r"\bdon't\b", re.IGNORECASE), "do not"),
    (re.compile(r"\bisn't\b", re.IGNORECASE), "is not"),
    (re.compile(r"\baren't\b", re.IGNORECASE), "are not"),
    (re.compile(r"\bwasn't\b", re.IGNORECASE), "was not"),
    (re.compile(r"\bweren't\b", re.IGNORECASE), "were not"),
    (re.compile(r"\bhasn't\b", re.IGNORECASE), "has not"),
    (re.compile(r"\bhaven't\b", re.IGNORECASE), "have not"),
    (re.compile(r"\bhadn't\b", re.IGNORECASE), "had not"),
    (re.compile(r"\bcouldn't\b", re.IGNORECASE), "could not"),
    (re.compile(r"\bwouldn't\b", re.IGNORECASE), "would not"),
    (re.compile(r"\bshouldn't\b", re.IGNORECASE), "should not"),
]


def clean_text_statement(text: str) -> str:
    """
    Cleans a statement text while strictly preserving contextual information
    (negations like NOT/NEVER/DID NOT/REJECTED, dates, numbers, names, and locations):
    - Normalizes Unicode using NFKC.
    - Expands standard negation contractions (e.g., didn't -> did not) so TF-IDF preserves 'not'.
    - Replaces URLs with '[URL]' and user mentions with '[USER]'.
    - Collapses redundant whitespace while preserving sentence punctuation and entities.
    """
    if text is None or pd.isna(text):
        return ""

    text = str(text)

    # 1. Unicode NFKC normalization (canonical decomposition + canonical composition)
    text = unicodedata.normalize("NFKC", text)

    # 2. Preserve negated polarity explicitly across contractions
    for pat, repl in _NEGATION_CONTRACTIONS:
        text = pat.sub(repl, text)

    # 3. Replace URLs with consistent [URL] placeholder
    text = URL_PATTERN.sub("[URL]", text)

    # 4. Replace user mentions with consistent [USER] placeholder
    text = USER_MENTION_PATTERN.sub("[USER]", text)

    # 5. Collapse unnecessary whitespace, tabs, and newlines into a single space
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_dataframe(df: pd.DataFrame, split_name: str = "train") -> pd.DataFrame:
    """
    Applies text cleaning to a DataFrame while strictly preserving original text,
    labels, and metadata.

    Args:
        df: Loaded DataFrame containing 'statement' and 'label'.
        split_name: Name of the split.

    Returns:
        Preprocessed DataFrame containing both 'statement' and 'cleaned_statement'.
    """
    df = df.copy()

    if "statement" not in df.columns:
        raise KeyError(
            f"Expected 'statement' column in DataFrame, found columns: {list(df.columns)}"
        )

    # Preserve original text intact
    if "original_statement" not in df.columns:
        df["original_statement"] = df["statement"]

    # Generate cleaned statement
    df["cleaned_statement"] = df["statement"].apply(clean_text_statement)

    # Safety assertion: check that labels were not altered or corrupted
    if "label" in df.columns:
        unique_labels = set(df["label"].dropna().unique())
        if not unique_labels.issubset({0, 1}):
            raise ValueError(
                f"[{split_name}] Binary labels must strictly be 0 or 1, got: {unique_labels}"
            )

    return df


def load_processed_splits(
    processed_dir: Optional[Path] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Loads train.csv, valid.csv, and test.csv from the processed directory.

    Args:
        processed_dir: Path to directory containing processed CSVs.

    Returns:
        Dictionary mapping split names to DataFrames.
    """
    source_dir = Path(processed_dir) if processed_dir is not None else DATASETS_PROCESSED_DIR

    required_splits = ["train", "valid", "test"]
    splits = {}

    missing_files = []
    for split in required_splits:
        file_path = source_dir / f"{split}.csv"
        if not file_path.exists():
            missing_files.append(file_path.name)
        else:
            splits[split] = pd.read_csv(file_path, dtype=str)
            # Ensure label is integer
            if "label" in splits[split].columns:
                splits[split]["label"] = splits[split]["label"].astype(int)

    if missing_files:
        raise FileNotFoundError(
            f"\n[ERROR] Processed files {missing_files} not found in:\n"
            f"  {source_dir.resolve()}\n\n"
            "Please run the dataset loading module first:\n"
            "  python src/data_io.py\n"
        )

    return splits


def run_preprocessing(
    input_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Path]]:
    """
    Orchestrates reading processed splits, cleaning text, and saving to cleaned directory.

    Args:
        input_dir: Directory containing processed datasets.
        output_dir: Directory to save cleaned datasets.

    Returns:
        Tuple of (cleaned_splits_dict, saved_paths_dict).
    """
    fix_seed(DEFAULT_RANDOM_SEED)

    out_dir = Path(output_dir) if output_dir is not None else DATASETS_CLEANED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 75)
    print(" EXECUTING DATA PREPROCESSING MODULE (NFKC, URL & USER SANITIZATION)")
    print("=" * 75)

    splits = load_processed_splits(input_dir)
    cleaned_splits = {}
    saved_paths = {}

    for split_name, df in splits.items():
        cleaned_df = preprocess_dataframe(df, split_name=split_name)
        cleaned_splits[split_name] = cleaned_df

        dest_file = out_dir / f"{split_name}.csv"
        cleaned_df.to_csv(dest_file, index=False, encoding="utf-8")
        saved_paths[split_name] = dest_file

        print(
            f"  [✓] Split '{split_name.upper()}': {len(cleaned_df)} records cleaned -> {dest_file.name}"
        )

    print(f"\n[+] Cleaned datasets saved successfully to: {out_dir.resolve()}\n")
    return cleaned_splits, saved_paths


if __name__ == "__main__":
    run_preprocessing()
