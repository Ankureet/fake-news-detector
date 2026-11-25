"""
Unit Tests for R2 Event-Disjoint Partitioning and Model Pipeline.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.models_lr import build_tfidf_lr_pipeline, compute_comprehensive_metrics
from src.splits import (
    optimize_event_disjoint_partition,
    create_event_disjoint_split,
)


def test_event_disjoint_strict_zero_overlap():
    """Verifies that the partitioner creates folds with strictly zero event overlap."""
    event_stats = pd.DataFrame(
        {
            "total": [300, 200, 150, 100, 80, 50, 40],
            "real":  [200, 100,  80,  60, 40, 25, 20],
            "fake":  [100, 100,  70,  40, 40, 25, 20],
        },
        index=["event_A", "event_B", "event_C", "event_D", "event_E", "event_F", "event_G"],
    )

    tr_evs, val_evs, te_evs, meta = optimize_event_disjoint_partition(
        event_stats, target_ratios=(0.70, 0.10, 0.20), seed=42
    )

    s_tr, s_va, s_te = set(tr_evs), set(val_evs), set(te_evs)

    # 1. Zero event overlap
    assert s_tr.isdisjoint(s_va), f"Overlap between Train and Val: {s_tr & s_va}"
    assert s_tr.isdisjoint(s_te), f"Overlap between Train and Test: {s_tr & s_te}"
    assert s_va.isdisjoint(s_te), f"Overlap between Val and Test: {s_va & s_te}"

    # 2. All events allocated
    assert s_tr | s_va | s_te == set(event_stats.index)

    # 3. Both classes exist in every fold
    for fold_name, ev_list in [("Train", tr_evs), ("Val", val_evs), ("Test", te_evs)]:
        real_sum = event_stats.loc[ev_list, "real"].sum()
        fake_sum = event_stats.loc[ev_list, "fake"].sum()
        assert real_sum > 0, f"{fold_name} fold has 0 Real records!"
        assert fake_sum > 0, f"{fold_name} fold has 0 Fake records!"


def test_create_event_disjoint_split_indices():
    """Verifies index disjointness and record mapping in create_event_disjoint_split."""
    records = []
    events = ["e1", "e2", "e3", "e4", "e5"]
    for ev in events:
        for i in range(20):
            records.append({
                "id": f"{ev}_{i}",
                "event": ev,
                "label": i % 2,
                "statement": f"Statement {i} about event {ev}",
                "cleaned_statement": f"statement {i} about event {ev}",
            })

    df = pd.DataFrame(records)
    tr_idx, val_idx, te_idx, report = create_event_disjoint_split(
        df, event_col="event", label_col="label", target_ratios=(0.60, 0.20, 0.20), seed=42
    )

    s_tr, s_va, s_te = set(tr_idx), set(val_idx), set(te_idx)

    # Check index disjointness
    assert s_tr.isdisjoint(s_va)
    assert s_tr.isdisjoint(s_te)
    assert s_va.isdisjoint(s_te)
    assert len(s_tr) + len(s_va) + len(s_te) == len(df)

    # Verify event allocation disjointness
    alloc = report["event_allocation"]
    tr_events = set(alloc["train_events"])
    val_events = set(alloc["val_events"])
    te_events = set(alloc["test_events"])

    assert tr_events.isdisjoint(val_events)
    assert tr_events.isdisjoint(te_events)
    assert val_events.isdisjoint(te_events)

    # Check that rows in tr_idx only belong to train events
    assert set(df.iloc[tr_idx]["event"].unique()).issubset(tr_events)
    assert set(df.iloc[val_idx]["event"].unique()).issubset(val_events)
    assert set(df.iloc[te_idx]["event"].unique()).issubset(te_events)


def test_pipeline_specifications_match_r0():
    """Ensures R2 model pipeline configuration matches R0 exactly."""
    pipe = build_tfidf_lr_pipeline(c_value=1.0, seed=42)

    tfidf = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]

    assert tfidf.ngram_range == (1, 2)
    assert tfidf.min_df == 2
    assert tfidf.sublinear_tf is True
    assert tfidf.norm == "l2"
    assert clf.class_weight == "balanced"
    assert clf.max_iter == 1000


if __name__ == "__main__":
    pytest.main(["-v", __file__])
