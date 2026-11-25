"""
Tests for LIAR Dataset I/O and Loading Module (src/data_io.py).
"""

import pytest
import pandas as pd
from pathlib import Path

from src.data_io import (
    LIAR_COLUMNS,
    BINARY_LABEL_MAPPING,
    load_single_split,
    resolve_raw_directory,
    save_processed_dataset,
)


def test_missing_raw_dataset_raises_informative_error(tmp_path: Path):
    """
    Ensures that when raw files are missing, the system raises FileNotFoundError
    with actionable instructions and does NOT generate fake data.
    """
    empty_dir = tmp_path / "empty_raw"
    empty_dir.mkdir()

    with pytest.raises(FileNotFoundError) as exc_info:
        resolve_raw_directory(raw_dir=empty_dir)

    error_msg = str(exc_info.value)
    assert "Raw LIAR dataset files were not found" in error_msg
    assert "train.tsv" in error_msg
    assert "valid.tsv" in error_msg
    assert "test.tsv" in error_msg


def test_column_assignment_and_label_mapping(tmp_path: Path):
    """
    Verifies that all 14 columns are assigned and that the 6 original classes
    are correctly converted into binary (fake=1, real=0) with original labels preserved.
    """
    # Create sample TSV lines representing each of the 6 classes
    tsv_content = (
        "1\tpants-fire\tStatement one about aliens.\ttopic1\tspeaker1\tjob1\tstate1\tparty1\t0\t1\t0\t0\t5\tdebate\n"
        "2\tfalse\tStatement two about taxes.\ttopic2\tspeaker2\tjob2\tstate2\tparty2\t1\t2\t0\t0\t0\tspeech\n"
        "3\tbarely-true\tStatement three about economy.\ttopic3\tspeaker3\tjob3\tstate3\tparty3\t3\t1\t2\t1\t0\ttweet\n"
        "4\thalf-true\tStatement four about health.\ttopic4\tspeaker4\tjob4\tstate4\tparty4\t0\t0\t4\t2\t0\tinterview\n"
        "5\tmostly-true\tStatement five about climate.\ttopic5\tspeaker5\tjob5\tstate5\tparty5\t0\t1\t1\t5\t0\trally\n"
        "6\ttrue\tStatement six about schools.\ttopic6\tspeaker6\tjob6\tstate6\tparty6\t0\t0\t1\t1\t8\ttownhall\n"
    )

    test_file = tmp_path / "train.tsv"
    test_file.write_text(tsv_content, encoding="utf-8")

    df = load_single_split(test_file, split_name="train")

    # Verify column count and names
    for col in LIAR_COLUMNS:
        assert col in df.columns

    # Verify original_label preservation
    assert "original_label" in df.columns
    assert list(df["original_label"]) == [
        "pants-fire",
        "false",
        "barely-true",
        "half-true",
        "mostly-true",
        "true",
    ]

    # Verify binary conversion:
    # pants-fire (1), false (1), barely-true (1), half-true (0), mostly-true (0), true (0)
    assert list(df["label"]) == [1, 1, 1, 0, 0, 0]


def test_missing_values_handled_safely(tmp_path: Path):
    """
    Verifies that rows with missing statement text are dropped safely,
    and missing metadata fields are filled without crashing.
    """
    tsv_content = (
        # Valid row
        "101\tfalse\tLegitimate statement.\ttopic\tspeaker\tjob\tstate\tparty\t0\t1\t0\t0\t0\tcontext\n"
        # Missing statement (empty text)
        "102\ttrue\t\ttopic\tspeaker\tjob\tstate\tparty\t0\t0\t0\t0\t0\tcontext\n"
        # Missing non-critical metadata (filled with tabs)
        "103\tmostly-true\tAnother valid statement.\t\t\t\t\t\t\t\t\t\t\t\n"
    )

    test_file = tmp_path / "test.tsv"
    test_file.write_text(tsv_content, encoding="utf-8")

    df = load_single_split(test_file, split_name="test")

    # The empty statement row (102) should be dropped safely
    assert len(df) == 2
    assert "102" not in df["id"].values

    # Row 103 should safely retain its statement and have sanitized metadata
    row_103 = df[df["id"] == "103"].iloc[0]
    assert row_103["statement"] == "Another valid statement."
    assert row_103["label"] == 0  # mostly-true -> 0


def test_save_processed_dataset(tmp_path: Path):
    """
    Verifies that save_processed_dataset exports CSV files properly to the target directory.
    """
    df_sample = pd.DataFrame({
        "id": ["1"],
        "label": [1],
        "original_label": ["false"],
        "statement": ["Test statement."],
    })

    splits = {"train": df_sample, "valid": df_sample, "test": df_sample}
    output_dir = tmp_path / "processed"

    saved = save_processed_dataset(splits, output_dir=output_dir)

    assert (output_dir / "train.csv").exists()
    assert (output_dir / "valid.csv").exists()
    assert (output_dir / "test.csv").exists()

    loaded_train = pd.read_csv(saved["train"])
    assert len(loaded_train) == 1
    assert loaded_train["label"].iloc[0] == 1


if __name__ == "__main__":
    pytest.main(["-v", __file__])

