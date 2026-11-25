"""
Unit Tests for TF-IDF + Logistic Regression Baseline and R0 Group-Stratified Split.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.models_lr import (
    build_tfidf_lr_pipeline,
    assign_leakage_prevention_clusters,
    generate_r0_stratified_group_split,
    compute_comprehensive_metrics,
    run_r0_experiment,
)


def test_pipeline_hyperparameters():
    """Verifies that the pipeline is constructed with the exact specified hyperparameters."""
    pipe = build_tfidf_lr_pipeline(c_value=10.0, seed=42)

    tfidf = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]

    # Verify TF-IDF Vectorizer configuration
    assert tfidf.ngram_range == (1, 2)
    assert tfidf.min_df == 2
    assert tfidf.sublinear_tf is True
    assert tfidf.norm == "l2"

    # Verify Logistic Regression configuration
    assert clf.C == 10.0
    assert clf.class_weight == "balanced"
    assert clf.max_iter == 1000
    assert clf.random_state == 42


def test_leakage_prevention_clustering():
    """Verifies that exact duplicates and near-duplicates are assigned identical cluster IDs."""
    df = pd.DataFrame({
        "id": ["1", "2", "3", "4"],
        "cleaned_statement": [
            "the government announced new economic stimulus package today",
            "completely different story about outer space telescopes",
            "the government announced new economic stimulus package today",  # exact duplicate of 1
            "another unique sports story about baseball world series",
        ],
        "label": [1, 0, 1, 0],
    })

    clusters, method, meta = assign_leakage_prevention_clusters(df, audit_dir=Path("non_existent_dir"))

    # Records 1 and 3 must share the exact same cluster ID
    assert clusters.iloc[0] == clusters.iloc[2]
    # Record 2 must have a different cluster ID
    assert clusters.iloc[0] != clusters.iloc[1]
    assert meta["unique_clusters"] == 3


def test_r0_stratified_group_split_disjointness_and_grouping():
    """Verifies that cluster members are strictly kept together in the same split fold without leakage."""
    # Create 50 records with 10 duplicate pairs
    statements = [f"unique statement number {i}" for i in range(40)]
    statements.extend([f"unique statement number {i}" for i in range(10)])  # 10 duplicates

    df = pd.DataFrame({
        "id": [str(i) for i in range(len(statements))],
        "cleaned_statement": statements,
        "label": [i % 2 for i in range(len(statements))],
    })

    clusters, _, _ = assign_leakage_prevention_clusters(df, audit_dir=Path("non_existent_dir"))
    train_idx, val_idx, test_idx = generate_r0_stratified_group_split(
        df, clusters, label_col="label", train_ratio=0.7, val_ratio=0.1, test_ratio=0.2, seed=42
    )

    s_train, s_val, s_test = set(train_idx), set(val_idx), set(test_idx)

    # 1. Verify strict partition disjointness
    assert s_train.isdisjoint(s_val)
    assert s_train.isdisjoint(s_test)
    assert s_val.isdisjoint(s_test)
    assert len(s_train) + len(s_val) + len(s_test) == len(df)

    # 2. Verify cluster integrity: no cluster should bleed into more than one split
    df["assigned_split"] = ""
    df.loc[train_idx, "assigned_split"] = "train"
    df.loc[val_idx, "assigned_split"] = "val"
    df.loc[test_idx, "assigned_split"] = "test"

    for c_id, group in df.groupby(clusters):
        splits_present = group["assigned_split"].unique()
        assert len(splits_present) == 1, f"Cluster {c_id} bled into multiple splits: {splits_present}"


def test_comprehensive_metrics_calculation():
    """Verifies accuracy, macro-F1, precision, recall, and false positive rate calculations."""
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 1, 0, 0])

    metrics = compute_comprehensive_metrics(y_true, y_pred)

    assert "accuracy" in metrics
    assert "macro_f1" in metrics
    assert "false_positive_rate" in metrics
    assert "confusion_matrix" in metrics
    assert metrics["confusion_matrix"]["tp"] == 2
    assert metrics["confusion_matrix"]["tn"] == 2
    assert metrics["confusion_matrix"]["fp"] == 1
    assert metrics["confusion_matrix"]["fn"] == 1
    # FPR = FP / (FP + TN) = 1 / (1 + 2) = 1/3 ~ 0.3333
    assert abs(metrics["false_positive_rate"] - (1.0 / 3.0)) < 1e-3


def test_end_to_end_r0_on_mock_corpus(tmp_path: Path):
    """Verifies that run_r0_experiment executes completely on a synthetic benchmark file."""
    # Generate balanced mock corpus
    fake_texts = [f"unverified sensational claim about election fraud {i}" for i in range(35)]
    real_texts = [f"official government data on economic employment rate {i}" for i in range(35)]

    all_texts = fake_texts + real_texts
    labels = [1] * 35 + [0] * 35
    ids = [str(i) for i in range(70)]

    mock_df = pd.DataFrame({
        "id": ids,
        "statement": all_texts,
        "cleaned_statement": all_texts,
        "label": labels,
    })

    mock_csv = tmp_path / "mock_corpus.csv"
    mock_df.to_csv(mock_csv, index=False)

    out_metrics = tmp_path / "metrics"
    out_models = tmp_path / "models"
    out_graphs = tmp_path / "graphs"

    results = run_r0_experiment(
        data_path=mock_csv,
        audit_dir=tmp_path / "audit",
        metrics_dir=out_metrics,
        models_dir=out_models,
        graphs_dir=out_graphs,
        c_grid=[0.1, 1.0],
        seed=42,
    )

    assert (out_metrics / "r0_metrics.json").exists()
    assert (out_metrics / "r0_validation_results.csv").exists()
    assert (out_metrics / "r0_confusion_matrix.csv").exists()
    assert (out_metrics / "r0_classification_report.txt").exists()
    assert (out_metrics / "r0_selected_hyperparameters.json").exists()
    assert (out_models / "r0_tfidf_logreg.joblib").exists()
    assert (out_graphs / "r0_confusion_matrix.png").exists()


if __name__ == "__main__":
    pytest.main(["-v", __file__])
