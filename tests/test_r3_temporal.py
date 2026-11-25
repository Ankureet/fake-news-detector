"""
Unit Tests for R3 Temporal Evaluation Protocol.

Verifies:
1. Chronological ordering: records sorted strictly by publication timestamp.
2. Temporal boundary integrity: max(Train) <= min(Val) <= min(Test).
3. Duplicate cluster separation: no duplicate or near-duplicate cluster crosses splits.
4. Index integrity: disjoint folds with exhaustive dataset coverage.
5. No future data in training: train timestamps strictly precede test period.
6. Pipeline specification parity with R0.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.pheme_loader import (
    CLEANED_PHEME_DIR,
    audit_and_preprocess_temporal_pheme,
    extract_and_load_pheme_dataset,
    save_prepared_pheme_datasets,
)
from src.models_lr import build_tfidf_lr_pipeline
from src.splits import create_temporal_split, find_duplicate_clusters


@pytest.fixture(scope="module")
def prepared_pheme_data():
    """Provides cleaned PHEME dataset for temporal testing."""
    cleaned_file = CLEANED_PHEME_DIR / "pheme_cleaned.csv"
    if not cleaned_file.exists():
        df_inc, df_exc, _ = extract_and_load_pheme_dataset()
        save_prepared_pheme_datasets(df_inc, df_exc)
    df = pd.read_csv(cleaned_file)
    df_sorted, audit_report = audit_and_preprocess_temporal_pheme(df)
    return df_sorted, audit_report


def test_chronological_ordering(prepared_pheme_data):
    """Verifies that timestamps are valid and strictly monotonically non-decreasing."""
    df_sorted, audit_report = prepared_pheme_data
    assert audit_report["missing_timestamps"] == 0
    assert audit_report["failed_parsing_count"] == 0
    assert len(df_sorted) == 1705

    # Check non-decreasing order
    dt_arr = df_sorted["dt_utc"].values
    for i in range(len(dt_arr) - 1):
        assert dt_arr[i] <= dt_arr[i + 1], f"Temporal inversion at index {i}: {dt_arr[i]} > {dt_arr[i+1]}"


def test_temporal_boundary_integrity(prepared_pheme_data):
    """Verifies that chronological split boundaries have zero temporal overlap."""
    df_sorted, _ = prepared_pheme_data
    train_idx, val_idx, test_idx, report = create_temporal_split(
        df_sorted, target_ratios=(0.70, 0.10, 0.20)
    )

    bounds = report["temporal_boundaries"]
    train_max = pd.to_datetime(bounds["train"]["end_utc"])
    val_min = pd.to_datetime(bounds["val"]["start_utc"])
    val_max = pd.to_datetime(bounds["val"]["end_utc"])
    test_min = pd.to_datetime(bounds["test"]["start_utc"])

    # Hard mathematical assertions
    assert train_max <= val_min, f"Train max ({train_max}) must be <= Val min ({val_min})"
    assert val_max <= test_min, f"Val max ({val_max}) must be <= Test min ({test_min})"

    checks = report["boundary_checks"]
    assert checks["train_max_le_val_min"] is True
    assert checks["val_max_le_test_min"] is True


def test_duplicate_cluster_separation(prepared_pheme_data):
    """Verifies that no duplicate or near-duplicate cluster crosses split boundaries."""
    df_sorted, _ = prepared_pheme_data
    train_idx, val_idx, test_idx, report = create_temporal_split(
        df_sorted, target_ratios=(0.70, 0.10, 0.20)
    )

    checks = report["boundary_checks"]
    assert checks["train_val_cluster_overlap_count"] == 0
    assert checks["train_test_cluster_overlap_count"] == 0
    assert checks["val_test_cluster_overlap_count"] == 0

    assert checks["train_val_exact_text_overlap_count"] == 0
    assert checks["train_test_exact_text_overlap_count"] == 0
    assert checks["val_test_exact_text_overlap_count"] == 0


def test_index_integrity(prepared_pheme_data):
    """Verifies index disjointness and complete dataset coverage."""
    df_sorted, _ = prepared_pheme_data
    train_idx, val_idx, test_idx, report = create_temporal_split(
        df_sorted, target_ratios=(0.70, 0.10, 0.20)
    )

    s_tr, s_va, s_te = set(train_idx), set(val_idx), set(test_idx)
    assert s_tr.isdisjoint(s_va), "Train and Val indices must be strictly disjoint!"
    assert s_tr.isdisjoint(s_te), "Train and Test indices must be strictly disjoint!"
    assert s_va.isdisjoint(s_te), "Val and Test indices must be strictly disjoint!"
    assert len(s_tr) + len(s_va) + len(s_te) == len(df_sorted), "Index union must cover all records!"


def test_no_future_data_in_training(prepared_pheme_data):
    """Ensures no future timestamp is ever present in training data."""
    df_sorted, _ = prepared_pheme_data
    train_idx, val_idx, test_idx, report = create_temporal_split(
        df_sorted, target_ratios=(0.70, 0.10, 0.20)
    )

    train_ts = df_sorted.iloc[train_idx]["dt_utc"]
    val_ts = df_sorted.iloc[val_idx]["dt_utc"]
    test_ts = df_sorted.iloc[test_idx]["dt_utc"]

    assert train_ts.max() <= val_ts.min()
    assert train_ts.max() < test_ts.min()
    assert val_ts.max() <= test_ts.min()


def test_pipeline_specifications_match_r0():
    """Verifies that the R3 TF-IDF + Logistic Regression pipeline config matches R0 exactly."""
    pipe = build_tfidf_lr_pipeline(c_value=1.0, seed=42)
    tfidf = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]

    assert tfidf.ngram_range == (1, 2)
    assert tfidf.min_df == 2
    assert tfidf.sublinear_tf is True
    assert tfidf.norm == "l2"

    assert clf.class_weight == "balanced"
    assert clf.max_iter == 1000
    assert clf.solver == "lbfgs"
    assert clf.random_state == 42
