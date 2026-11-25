"""
LIAR Dataset Loader and Preprocessor.

Loads the raw LIAR benchmark dataset (Wang, ACL 2017), normalizes columns into the
canonical schema, maps 6 fine-grained truthfulness ratings to binary (fake=1, real=0),
cleans text, handles missing values, and identifies exact and near-duplicate statements.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import urllib.request
import pandas as pd

from src.config import (
    LIAR_RAW_DIR,
    LIAR_PROCESSED_DIR,
    LIAR_RAW_COLUMNS,
    LIAR_LABEL_MAPPING_STANDARD,
    LIAR_LABEL_MAPPING_EXTREME,
    CANONICAL_COLUMNS,
)
from src.data.base_loader import BaseDatasetLoader
from src.utils.logger import get_logger
from src.utils.text_utils import (
    normalize_text,
    sanitize_metadata_field,
    detect_exact_duplicates,
    detect_near_duplicates,
)

logger = get_logger("LIARLoader")

# Public mirror URLs for standard LIAR benchmark TSV files
LIAR_URLS = {
    "train": "https://raw.githubusercontent.com/thiagorainmaker92/liar-dataset/master/train.tsv",
    "valid": "https://raw.githubusercontent.com/thiagorainmaker92/liar-dataset/master/valid.tsv",
    "test": "https://raw.githubusercontent.com/thiagorainmaker92/liar-dataset/master/test.tsv",
}


class LIARLoader(BaseDatasetLoader):
    """
    Handles loading, binary label conversion, text normalization, and duplicate
    auditing for the LIAR benchmark dataset.
    """

    def __init__(
        self,
        raw_dir: Path = LIAR_RAW_DIR,
        processed_dir: Path = LIAR_PROCESSED_DIR,
        mapping_mode: str = "standard",
        lowercase_text: bool = True,
    ):
        """
        Initializes the LIARLoader.

        Args:
            raw_dir: Directory containing raw TSV files (train.tsv, valid.tsv, test.tsv).
            processed_dir: Directory to save standardized CSV files.
            mapping_mode: 'standard' (6-to-2: pants-fire, false, barely-true -> 1; rest -> 0)
                          or 'extreme' (pants-fire, false -> 1; mostly-true, true -> 0; drop others).
            lowercase_text: Whether to convert statement text to lowercase.
        """
        super().__init__("liar", raw_dir, processed_dir)
        self.mapping_mode = mapping_mode
        self.lowercase_text = lowercase_text

        if mapping_mode == "standard":
            self.label_mapping = LIAR_LABEL_MAPPING_STANDARD
        elif mapping_mode == "extreme":
            self.label_mapping = LIAR_LABEL_MAPPING_EXTREME
        else:
            raise ValueError(
                f"Unknown mapping_mode '{mapping_mode}'. Use 'standard' or 'extreme'."
            )

    def download_if_missing(self) -> None:
        """
        Attempts to download raw LIAR TSV files from the public repository
        if they are not already present in raw_dir.
        """
        for split_name, url in LIAR_URLS.items():
            dest_file = self.raw_dir / f"{split_name}.tsv"
            if not dest_file.exists():
                logger.info(f"Downloading {split_name}.tsv to {dest_file}...")
                try:
                    urllib.request.urlretrieve(url, dest_file)
                    logger.info(f"Successfully downloaded {split_name}.tsv")
                except Exception as e:
                    logger.warning(
                        f"Could not automatically download {split_name}.tsv from {url}: {e}. "
                        f"You can manually place '{split_name}.tsv' in {self.raw_dir}."
                    )

    def create_mock_sample_if_empty(self) -> None:
        """
        Creates synthetic benchmark-format sample TSV files if raw directory is completely empty,
        enabling offline execution and immediate verification.
        """
        sample_file = self.raw_dir / "train.tsv"
        if (
            (self.raw_dir / "train.tsv").exists()
            or (self.raw_dir / "valid.tsv").exists()
            or (self.raw_dir / "test.tsv").exists()
        ):
            return

        logger.info(
            f"No raw files found in {self.raw_dir}. Generating sample LIAR benchmark TSV files for demonstration..."
        )

        sample_rows_train = [
            ["1001.json", "false", "Says the federal government owns 80 percent of Nevada's land.", "energy,land", "ted-cruz", "Senator", "Texas", "republican", 5, 8, 3, 4, 2, "presidential debate"],
            ["1002.json", "true", "The unemployment rate in the U.S. fell to 4.1 percent in October 2017.", "economy,jobs", "barack-obama", "Former President", "Illinois", "democrat", 1, 2, 4, 7, 0, "speech in Chicago"],
            ["1003.json", "pants-fire", "NASA admits that climate change occurs because of changes in Earth's solar orbit, not SUVs.", "climate-change", "blog-posting", "Online Writer", "Florida", "none", 1, 3, 0, 0, 4, "viral blog post"],
            ["1004.json", "mostly-true", "More than 90 percent of Americans support universal background checks for gun purchases.", "guns", "joe-biden", "President", "Delaware", "democrat", 2, 1, 5, 8, 0, "press conference"],
            ["1005.json", "barely-true", "Under the new tax law, 83 percent of tax cuts go to the top 1 percent.", "taxes", "bernie-sanders", "Senator", "Vermont", "democrat", 6, 2, 3, 5, 1, "interview on CBS"],
            ["1006.json", "half-true", "The United States is the only industrialized nation without universal health care.", "health-care", "alexandria-ocasio-cortez", "Representative", "New York", "democrat", 1, 2, 6, 3, 0, "town hall event"],
            ["1007.json", "false", "Says the federal government owns 80 percent of Nevada's land.", "energy,land", "ted-cruz", "Senator", "Texas", "republican", 5, 8, 3, 4, 2, "campaign rally repeat"],  # Exact duplicate text for testing
            ["1008.json", "pants-fire", "NASA admits climate change is due to Earth solar orbit and not human vehicles.", "climate-change", "facebook-post", "Social Media User", "Ohio", "none", 0, 1, 0, 0, 3, "Facebook post"], # Near duplicate of 1003
        ]

        sample_rows_valid = [
            ["2001.json", "true", "The federal minimum wage has remained at $7.25 per hour since 2009.", "economy,labor", "hillary-clinton", "Candidate", "New York", "democrat", 0, 1, 2, 5, 0, "campaign speech"],
            ["2002.json", "false", "Our trade deficit with China has reached 500 billion dollars a year.", "trade,economy", "donald-trump", "President", "New York", "republican", 4, 10, 6, 3, 5, "rally in Ohio"],
            ["2003.json", "pants-fire", "Vaccines alter your DNA permanently according to CDC documents.", "health,vaccines", "internet-meme", "Online User", "California", "none", 0, 2, 0, 0, 5, "Twitter thread"],
            ["2004.json", "mostly-true", "Wind and solar energy costs have dropped by over 70 percent over the past decade.", "energy", "al-gore", "Former VP", "Tennessee", "democrat", 1, 0, 3, 6, 0, "climate summit"],
        ]

        sample_rows_test = [
            ["3001.json", "barely-true", "Crime is at historic highs across all American major cities.", "crime", "donald-trump", "President", "New York", "republican", 4, 10, 6, 3, 5, "interview on Fox News"],
            ["3002.json", "true", "Social Security provides benefits to approximately 65 million Americans every month.", "social-security", "ron-wyden", "Senator", "Oregon", "democrat", 0, 0, 1, 4, 0, "Senate floor debate"],
            ["3003.json", "false", "The proposed legislation will completely eliminate private health insurance within six months.", "health-care", "mitch-mcconnell", "Senator", "Kentucky", "republican", 2, 4, 3, 5, 1, "press briefing"],
        ]

        for split_name, rows in [("train", sample_rows_train), ("valid", sample_rows_valid), ("test", sample_rows_test)]:
            dest_file = self.raw_dir / f"{split_name}.tsv"
            df = pd.DataFrame(rows, columns=LIAR_RAW_COLUMNS)
            df.to_csv(dest_file, sep="\t", index=False, header=False)
            logger.info(f"Created sample raw TSV for {split_name}: {dest_file}")

    def load_raw(self) -> Dict[str, pd.DataFrame]:
        """
        Loads the train, valid, and test TSV files from the raw directory.
        If files are missing, it attempts to download or creates sample files.

        Returns:
            Dictionary with keys 'train', 'valid', and 'test' mapping to raw DataFrames.
        """
        self.download_if_missing()
        self.create_mock_sample_if_empty()

        splits = {}
        for split_name in ["train", "valid", "test"]:
            file_path = self.raw_dir / f"{split_name}.tsv"
            if not file_path.exists():
                raise FileNotFoundError(
                    f"Raw LIAR file not found at: {file_path}. "
                    f"Please place 'train.tsv', 'valid.tsv', and 'test.tsv' in {self.raw_dir}."
                )

            logger.info(f"Loading raw LIAR split '{split_name}' from {file_path}...")
            # LIAR benchmark files are tab-separated and have no header
            df = pd.read_csv(
                file_path,
                sep="\t",
                header=None,
                names=LIAR_RAW_COLUMNS,
                quoting=3,  # QUOTE_NONE to avoid parsing issues with unescaped quotes
                dtype=str,
                on_bad_lines="skip",
            )
            splits[split_name] = df
            logger.info(f"Loaded {len(df)} raw rows for split '{split_name}'.")

        return splits

    def preprocess_split(self, df: pd.DataFrame, split_name: str) -> pd.DataFrame:
        """
        Transforms a raw LIAR split into the canonical schema:
        1. Filters out records with missing or empty statements.
        2. Applies the binary label mapping.
        3. Cleans and normalizes the text.
        4. Cleans metadata attributes (speaker, context, party, etc.).
        5. Identifies unavailable metadata (explicitly sets timestamp to None).

        Args:
            df: Raw DataFrame for the split.
            split_name: Name of the split ('train', 'valid', 'test').

        Returns:
            Standardized DataFrame matching CANONICAL_COLUMNS.
        """
        logger.info(f"Preprocessing split '{split_name}' ({len(df)} initial records)...")
        initial_count = len(df)

        # 1. Handle missing/null statement text
        df = df[df["statement"].notna()].copy()
        df["statement"] = df["statement"].astype(str).str.strip()
        df = df[df["statement"] != ""].copy()
        dropped_missing_text = initial_count - len(df)
        if dropped_missing_text > 0:
            logger.warning(
                f"[{split_name}] Dropped {dropped_missing_text} records due to missing statement text."
            )

        # 2. Map labels to binary: Fake = 1, Real = 0
        df["original_label"] = df["label"].astype(str).str.strip().str.lower()

        if self.mapping_mode == "extreme":
            # Exclude rows whose labels are not in the extreme mapping
            df = df[df["original_label"].isin(self.label_mapping.keys())].copy()
            logger.info(
                f"[{split_name}] Extreme mapping mode retained {len(df)} rows after dropping ambiguous labels."
            )

        df["label"] = df["original_label"].map(self.label_mapping)

        # Safety check: drop any records where label mapping resulted in NaN
        unmapped_mask = df["label"].isna()
        if unmapped_mask.any():
            unmapped_count = int(unmapped_mask.sum())
            unmapped_labels = df.loc[unmapped_mask, "original_label"].unique()
            logger.warning(
                f"[{split_name}] Dropped {unmapped_count} records with unmapped labels: {unmapped_labels}"
            )
            df = df[~unmapped_mask].copy()

        df["label"] = df["label"].astype(int)

        # 3. Clean and normalize statement text
        df["raw_text"] = df["statement"]
        df["text"] = df["statement"].apply(
            lambda t: normalize_text(
                t,
                lowercase=self.lowercase_text,
                clean_whitespace=True,
                decode_html=True,
                strip_urls=False,
            )
        )

        # 4. Clean metadata fields
        df["speaker"] = df["speaker"].apply(sanitize_metadata_field)
        df["speaker_job"] = df["speaker_job"].apply(sanitize_metadata_field)
        df["state"] = df["state_info"].apply(sanitize_metadata_field)
        df["party"] = df["party_affiliation"].apply(sanitize_metadata_field)
        df["context"] = df["context"].apply(sanitize_metadata_field)
        df["subject"] = df["subject"].apply(sanitize_metadata_field)

        # 5. Unavailable metadata in raw LIAR benchmark:
        # The standard 14-column LIAR TSV does not provide an explicit date/time column.
        # Following research integrity rules, we explicitly record timestamp as None
        # rather than fabricating synthetic dates.
        df["timestamp"] = None

        # 6. Metadata tags
        df["id"] = df["id"].astype(str)
        df["dataset"] = "liar"
        df["split"] = split_name

        # 7. Reorder strictly according to CANONICAL_COLUMNS
        processed_df = df[CANONICAL_COLUMNS].reset_index(drop=True)
        logger.info(
            f"Preprocessed split '{split_name}' complete: {len(processed_df)} valid records retained."
        )

        return processed_df

    def audit_duplicates(
        self,
        splits: Dict[str, pd.DataFrame],
        near_duplicate_threshold: float = 0.85,
    ) -> Dict[str, Any]:
        """
        Audits exact and near-duplicate records within each split and across splits.

        Args:
            splits: Dictionary of preprocessed split DataFrames.
            near_duplicate_threshold: Jaccard similarity threshold for near-duplicates.

        Returns:
            Dictionary containing exact and near duplicate audit findings.
        """
        audit_results: Dict[str, Any] = {"exact_duplicates": {}, "near_duplicates": {}}

        # Combine all splits for an overall duplicate audit
        all_dfs = []
        for split_name, df in splits.items():
            df_with_split = df.copy()
            df_with_split["source_split"] = split_name
            all_dfs.append(df_with_split)

            # Within-split exact duplicates
            dup_rows, redundant_count = detect_exact_duplicates(df, text_column="text")
            audit_results["exact_duplicates"][split_name] = {
                "total_duplicate_rows": len(dup_rows),
                "redundant_records": redundant_count,
            }

            # Within-split near duplicates (sample capped for speed)
            near_dups = detect_near_duplicates(
                df,
                text_column="text",
                id_column="id",
                threshold=near_duplicate_threshold,
                max_candidates_to_check=1000,
            )
            audit_results["near_duplicates"][split_name] = {
                "pairs_found": len(near_dups),
                "sample_pairs": near_dups[:3],
            }

        # Cross-split duplicate detection (Critical to prevent train/test leakage!)
        combined = pd.concat(all_dfs, ignore_index=True)
        cross_dup_mask = combined.duplicated(subset=["text"], keep=False)
        cross_duplicates = combined[cross_dup_mask]

        # Check specifically if any train text appears in valid or test
        train_texts = set(splits.get("train", pd.DataFrame())["text"].dropna())
        val_test_overlap = 0
        overlapping_ids = []

        for eval_split in ["valid", "test"]:
            if eval_split in splits:
                eval_df = splits[eval_split]
                leak_mask = eval_df["text"].isin(train_texts)
                overlap_count = int(leak_mask.sum())
                if overlap_count > 0:
                    logger.warning(
                        f"[DATA LEAKAGE WARNING] {overlap_count} statements in '{eval_split}' "
                        f"also appear verbatim in 'train'!"
                    )
                    overlapping_ids.extend(eval_df.loc[leak_mask, "id"].tolist())
                val_test_overlap += overlap_count

        audit_results["cross_split_leakage"] = {
            "total_cross_split_duplicates": len(cross_duplicates),
            "train_eval_verbatim_overlap_count": val_test_overlap,
            "overlapping_eval_ids": overlapping_ids[:10],
        }

        return audit_results

    def run_pipeline(
        self,
        save: bool = True,
        audit_dups: bool = True,
    ) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
        """
        Executes the complete loading, preprocessing, schema validation, and auditing pipeline.

        Args:
            save: Whether to save processed CSV files to data/processed/liar/.
            audit_dups: Whether to run duplicate detection audit.

        Returns:
            Tuple of:
              - Dictionary of processed DataFrames {'train': df, 'valid': df, 'test': df}
              - Pipeline execution summary dict
        """
        logger.info("=" * 60)
        logger.info("STARTING LIAR DATASET PREPROCESSING PIPELINE")
        logger.info(f"Mapping mode: {self.mapping_mode}")
        logger.info("=" * 60)

        raw_splits = self.load_raw()
        processed_splits = {}

        for split_name, raw_df in raw_splits.items():
            processed_df = self.preprocess_split(raw_df, split_name)
            self.validate_canonical_schema(processed_df)
            processed_splits[split_name] = processed_df

        saved_files = {}
        if save:
            saved_files = self.save_processed(processed_splits)

        summary = self.generate_summary(processed_splits)
        summary["saved_files"] = {k: str(v) for k, v in saved_files.items()}
        summary["mapping_mode"] = self.mapping_mode
        summary["canonical_columns"] = CANONICAL_COLUMNS

        if audit_dups:
            logger.info("Running exact and near-duplicate audit...")
            duplicate_audit = self.audit_duplicates(processed_splits)
            summary["duplicate_audit"] = duplicate_audit

        logger.info("=" * 60)
        logger.info("LIAR PIPELINE COMPLETED SUCCESSFULLY")
        logger.info(f"Total processed records: {summary['total_records']}")
        logger.info(
            f"Overall distribution: {summary['overall_class_distribution']['fake']} Fake (1), "
            f"{summary['overall_class_distribution']['real']} Real (0)"
        )
        logger.info("=" * 60)

        return processed_splits, summary
