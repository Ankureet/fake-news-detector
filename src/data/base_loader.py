"""
Abstract Base Dataset Loader.

Defines the contract and canonical schema enforcement for all datasets in the
robustness evaluation framework (LIAR, FakeNewsNet, PHEME).
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd

from src.config import CANONICAL_COLUMNS
from src.utils.logger import get_logger

logger = get_logger("BaseDatasetLoader")


class BaseDatasetLoader(ABC):
    """
    Abstract base class providing standard loading, preprocessing,
    and schema validation routines across all fake news datasets.
    """

    def __init__(self, dataset_name: str, raw_dir: Path, processed_dir: Path):
        self.dataset_name = dataset_name
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def load_raw(self) -> Dict[str, pd.DataFrame]:
        """
        Loads the raw dataset files from disk or downloads them if missing.

        Returns:
            Dictionary mapping split names (e.g. 'train', 'valid', 'test') to DataFrames.
        """
        pass

    @abstractmethod
    def preprocess_split(self, df: pd.DataFrame, split_name: str) -> pd.DataFrame:
        """
        Applies cleaning, column mapping, and binary label conversion to a single split.

        Args:
            df: Raw DataFrame of the split.
            split_name: Name of the split (e.g., 'train', 'valid', 'test').

        Returns:
            Preprocessed DataFrame matching CANONICAL_COLUMNS.
        """
        pass

    def validate_canonical_schema(self, df: pd.DataFrame) -> bool:
        """
        Validates that a processed DataFrame adheres strictly to the canonical schema.

        Args:
            df: DataFrame to validate.

        Raises:
            ValueError: If missing required columns or if labels are invalid.

        Returns:
            True if schema is valid.
        """
        missing_cols = [c for c in CANONICAL_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ValueError(
                f"[{self.dataset_name}] Processed DataFrame is missing canonical columns: {missing_cols}"
            )

        # Validate binary labels: must only contain 0 and 1, no NaNs
        unique_labels = set(df["label"].dropna().unique())
        if not unique_labels.issubset({0, 1}):
            raise ValueError(
                f"[{self.dataset_name}] 'label' column must be strictly binary (0 or 1), got: {unique_labels}"
            )

        if df["label"].isna().any():
            nan_count = int(df["label"].isna().sum())
            raise ValueError(
                f"[{self.dataset_name}] 'label' column contains {nan_count} NaN values. All labels must be resolved."
            )

        if df["text"].isna().any() or (df["text"].str.strip() == "").any():
            empty_count = int((df["text"].isna() | (df["text"].str.strip() == "")).sum())
            logger.warning(
                f"[{self.dataset_name}] Found {empty_count} records with empty text. Recommend dropping before modeling."
            )

        return True

    def save_processed(self, splits: Dict[str, pd.DataFrame]) -> Dict[str, Path]:
        """
        Saves preprocessed and schema-validated splits as CSV files.

        Args:
            splits: Dictionary mapping split names to standardized DataFrames.

        Returns:
            Dictionary mapping split names to saved file paths.
        """
        saved_paths = {}
        for split_name, df in splits.items():
            self.validate_canonical_schema(df)
            output_file = self.processed_dir / f"{split_name}.csv"
            df.to_csv(output_file, index=False, encoding="utf-8")
            logger.info(
                f"[{self.dataset_name}] Saved standardized {split_name} split to {output_file} ({len(df)} rows)"
            )
            saved_paths[split_name] = output_file
        return saved_paths

    def generate_summary(self, splits: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """
        Computes summary statistics across all processed splits.

        Args:
            splits: Dictionary mapping split names to DataFrames.

        Returns:
            Dictionary containing dataset summary information.
        """
        summary = {
            "dataset": self.dataset_name,
            "splits": {},
            "total_records": 0,
            "overall_class_distribution": {},
        }

        total_fake = 0
        total_real = 0

        for split_name, df in splits.items():
            n_rows = len(df)
            n_fake = int((df["label"] == 1).sum())
            n_real = int((df["label"] == 0).sum())
            fake_ratio = round(n_fake / n_rows, 4) if n_rows > 0 else 0.0

            # Count missing values per column
            missing_stats = df.isna().sum().to_dict()

            summary["splits"][split_name] = {
                "records": n_rows,
                "fake_count (1)": n_fake,
                "real_count (0)": n_real,
                "fake_prevalence": fake_ratio,
                "unique_speakers": int(df["speaker"].nunique(dropna=True)),
                "missing_fields": {k: int(v) for k, v in missing_stats.items() if v > 0},
            }
            summary["total_records"] += n_rows
            total_fake += n_fake
            total_real += n_real

        total_records = summary["total_records"]
        summary["overall_class_distribution"] = {
            "total": total_records,
            "fake": total_fake,
            "real": total_real,
            "fake_percentage": round(total_fake / total_records * 100, 2) if total_records > 0 else 0.0,
            "real_percentage": round(total_real / total_records * 100, 2) if total_records > 0 else 0.0,
        }

        return summary
