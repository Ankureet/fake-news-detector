"""
Unit Tests for LIAR Loader and Preprocessing Utilities.
"""

import pytest
import pandas as pd
from pathlib import Path

from src.config import CANONICAL_COLUMNS, LIAR_LABEL_MAPPING_STANDARD
from src.data.liar_loader import LIARLoader
from src.utils.text_utils import (
    normalize_text,
    sanitize_metadata_field,
    detect_exact_duplicates,
    detect_near_duplicates,
    jaccard_similarity,
)
from src.utils.seed import fix_seed


def test_seed_reproducibility():
    """Verify that random seed setting is deterministic."""
    fix_seed(123)
    import random
    import numpy as np
    val_py_1 = random.random()
    val_np_1 = np.random.rand()

    fix_seed(123)
    val_py_2 = random.random()
    val_np_2 = np.random.rand()

    assert val_py_1 == val_py_2
    assert val_np_1 == val_np_2


def test_text_normalization():
    """Test text cleaning, whitespace collapsing, and unescaping."""
    raw = "  This   is a test &amp; demo with “smart quotes” and  \n extra spaces.  "
    cleaned = normalize_text(raw, lowercase=True)
    assert cleaned == 'this is a test & demo with "smart quotes" and extra spaces.'


def test_metadata_sanitization():
    """Test mapping of empty / null representations to None."""
    assert sanitize_metadata_field("nan") is None
    assert sanitize_metadata_field("Unknown") is None
    assert sanitize_metadata_field("  none ") is None
    assert sanitize_metadata_field("Barack Obama") == "Barack Obama"


def test_exact_duplicate_detection():
    """Test detection of verbatim duplicate statements."""
    df = pd.DataFrame({
        "id": [1, 2, 3],
        "text": ["Duplicate statement", "Unique statement", "Duplicate statement"],
    })
    dups, redundant_count = detect_exact_duplicates(df, text_column="text")
    assert redundant_count == 1
    assert len(dups) == 2


def test_near_duplicate_detection():
    """Test fuzzy duplicate detection with character n-grams."""
    df = pd.DataFrame({
        "id": ["s1", "s2", "s3"],
        "text": [
            "the president announced the new federal annual budget proposal for national infrastructure today",
            "the president announced the new federal annual budget proposal for national infrastructure yesterday",
            "completely unrelated story about football game scores",
        ],
    })
    near_dups = detect_near_duplicates(df, text_column="text", id_column="id", threshold=0.8)
    assert len(near_dups) >= 1
    assert near_dups[0]["id_1"] == "s1"
    assert near_dups[0]["id_2"] == "s2"
    assert near_dups[0]["similarity"] >= 0.8


def test_liar_loader_pipeline(tmp_path: Path):
    """Test the end-to-end LIAR pipeline on mock sample data."""
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)

    loader = LIARLoader(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        mapping_mode="standard",
    )

    splits, summary = loader.run_pipeline(save=True, audit_dups=True)

    assert "train" in splits
    assert "valid" in splits
    assert "test" in splits

    for split_name, df in splits.items():
        # Validate columns strictly match canonical schema
        assert list(df.columns) == CANONICAL_COLUMNS
        # Validate labels are strictly binary {0, 1}
        assert set(df["label"].unique()).issubset({0, 1})
        # Validate no empty text
        assert not df["text"].isna().any()
        assert (df["text"].str.strip() != "").all()
        # Verify timestamp is explicitly documented as None (no fake timestamps)
        assert df["timestamp"].isna().all()

    # Check files were written
    assert (processed_dir / "train.csv").exists()
    assert (processed_dir / "valid.csv").exists()
    assert (processed_dir / "test.csv").exists()
