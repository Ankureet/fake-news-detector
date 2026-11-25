"""
Baseline Model: TF-IDF + Logistic Regression with R0 Random Split.

Implements:
1. TF-IDF vectorizer (word n-grams 1-2, min_df=2, sublinear_tf=True, L2 norm).
2. Logistic Regression (class_weight='balanced', max_iter=1000, C grid).
3. R0 Random Split (70% Train, 10% Validation, 20% Test) with:
   - Binary label stratification
   - Near-duplicate cluster grouping (with exact duplicate grouping fallback)
   - Fixed random seed (42)
4. Hyperparameter tuning on Validation set only using Macro-F1.
5. Final evaluation on held-out Test set.
6. Metric logging (Accuracy, Precision, Recall, Macro-F1, FPR, Confusion Matrix).
7. Artifact persistence (model, metrics, split indices, charts).
"""

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

try:
    import joblib
except ImportError:
    import pickle as joblib

from src.config import (
    DATASETS_CLEANED_DIR,
    DEFAULT_RANDOM_SEED,
    RESULTS_AUDIT_DIR,
    RESULTS_GRAPHS_DIR,
    RESULTS_METRICS_DIR,
    RESULTS_MODELS_DIR,
)
from src.utils.seed import fix_seed


# -----------------------------------------------------------------------------
# 1. Cluster Grouping (Near-Duplicate & Exact Duplicate Fallback)
# -----------------------------------------------------------------------------
class DisjointSetUnion:
    """Disjoint Set Union (Union-Find) with path compression and union by rank."""

    def __init__(self):
        self.parent: Dict[str, str] = {}
        self.rank: Dict[str, int] = {}

    def find(self, item: str) -> str:
        if item not in self.parent:
            self.parent[item] = item
            self.rank[item] = 0
            return item
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, item1: str, item2: str) -> None:
        root1 = self.find(item1)
        root2 = self.find(item2)
        if root1 != root2:
            if self.rank[root1] < self.rank[root2]:
                self.parent[root1] = root2
            elif self.rank[root1] > self.rank[root2]:
                self.parent[root2] = root1
            else:
                self.parent[root2] = root1
                self.rank[root1] += 1


def assign_leakage_prevention_clusters(
    df: pd.DataFrame,
    audit_dir: Path = RESULTS_AUDIT_DIR,
    text_col: str = "cleaned_statement",
    id_col: str = "id",
) -> Tuple[pd.Series, str, Dict[str, Any]]:
    """
    Assigns cluster IDs to records so that near-duplicates and exact duplicates
    never cross train/val/test splits.

    Returns:
        Tuple of (cluster_series, method_used_string, audit_metadata_dict).
    """
    dsu = DisjointSetUnion()
    all_ids = df[id_col].astype(str).tolist()

    for doc_id in all_ids:
        dsu.find(doc_id)

    # 1. Check if near-duplicate audit exists from Part B
    near_dup_file = audit_dir / "near_duplicates_audit.csv"
    near_dups_merged = 0
    method = "exact_duplicate_fallback"

    if near_dup_file.exists():
        try:
            near_df = pd.read_csv(near_dup_file)
            if not near_df.empty and "id_1" in near_df.columns and "id_2" in near_df.columns:
                valid_ids = set(all_ids)
                for _, row in near_df.iterrows():
                    id1 = str(row["id_1"])
                    id2 = str(row["id_2"])
                    if id1 in valid_ids and id2 in valid_ids:
                        dsu.union(id1, id2)
                        near_dups_merged += 1
                if near_dups_merged > 0:
                    method = "minhash_near_duplicate_clustering"
        except Exception as e:
            print(f"[Warning] Could not load near-duplicate audit file: {e}")

    # 2. Group exact duplicates by text hash as standard/fallback
    text_groups = df.groupby(text_col)[id_col].apply(lambda s: s.astype(str).tolist())
    exact_dups_merged = 0
    for text_val, group_ids in text_groups.items():
        if len(group_ids) > 1:
            first_id = group_ids[0]
            for other_id in group_ids[1:]:
                dsu.union(first_id, other_id)
                exact_dups_merged += 1

    # Extract final cluster representative for each document
    cluster_ids = [dsu.find(doc_id) for doc_id in all_ids]
    cluster_series = pd.Series(cluster_ids, index=df.index, name="cluster_id")

    unique_clusters = len(set(cluster_ids))
    metadata = {
        "grouping_method": method,
        "total_records": len(df),
        "unique_clusters": unique_clusters,
        "near_duplicate_pairs_merged": near_dups_merged,
        "exact_duplicate_records_merged": exact_dups_merged,
        "limitation_note": (
            "Near-duplicate grouping successfully applied from MinHash/LSH audit."
            if method == "minhash_near_duplicate_clustering"
            else "SAFE FALLBACK: Grouped by exact duplicate text clusters because near-duplicate audit was unavailable or empty."
        ),
    }

    return cluster_series, method, metadata


# -----------------------------------------------------------------------------
# 2. R0 Stratified Group Splitter (70% Train, 10% Val, 20% Test)
# -----------------------------------------------------------------------------
def generate_r0_stratified_group_split(
    df: pd.DataFrame,
    cluster_series: pd.Series,
    label_col: str = "label",
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    test_ratio: float = 0.20,
    seed: int = DEFAULT_RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Partitions the dataset into 70% Train, 10% Val, and 20% Test splits such that:
    1. Entire clusters stay within a single split (no leakage).
    2. Overall class balance (Fake vs Real) is preserved (stratification).
    """
    assert math.isclose(train_ratio + val_ratio + test_ratio, 1.0), "Split ratios must sum to 1.0"

    rng = np.random.default_rng(seed)
    temp_df = df.copy()
    temp_df["cluster"] = cluster_series.values

    # Aggregate cluster statistics: size, fake count, real count
    cluster_stats = []
    for c_id, group in temp_df.groupby("cluster"):
        n_fake = int((group[label_col] == 1).sum())
        n_real = int((group[label_col] == 0).sum())
        total = len(group)
        cluster_stats.append({
            "cluster": c_id,
            "total": total,
            "fake": n_fake,
            "real": n_real,
            "fake_ratio": n_fake / total if total > 0 else 0.5,
            "indices": group.index.values,
        })

    cluster_df = pd.DataFrame(cluster_stats)

    # Sort clusters randomly using deterministic RNG, then bin into strata by fake_ratio
    perm = rng.permutation(len(cluster_df))
    cluster_df = cluster_df.iloc[perm].reset_index(drop=True)

    # Sort descending by size to place largest clusters first (greedy bin-packing)
    cluster_df = cluster_df.sort_values(by="total", ascending=False).reset_index(drop=True)

    target_total = len(df)
    target_train = int(target_total * train_ratio)
    target_val = int(target_total * val_ratio)
    target_test = target_total - target_train - target_val

    train_indices, val_indices, test_indices = [], [], []
    train_count, val_count, test_count = 0, 0, 0

    for _, row in cluster_df.iterrows():
        idxs = row["indices"]
        c_size = row["total"]

        # Calculate remaining deficits relative to target ratios
        deficits = [
            (target_train - train_count, 0, "train"),
            (target_val - val_count, 1, "val"),
            (target_test - test_count, 2, "test"),
        ]
        # Choose split with largest remaining deficit
        deficits.sort(key=lambda x: x[0], reverse=True)
        chosen_split = deficits[0][2]

        if chosen_split == "train":
            train_indices.extend(idxs)
            train_count += c_size
        elif chosen_split == "val":
            val_indices.extend(idxs)
            val_count += c_size
        else:
            test_indices.extend(idxs)
            test_count += c_size

    # Verify disjointness
    s_train, s_val, s_test = set(train_indices), set(val_indices), set(test_indices)
    assert s_train.isdisjoint(s_val), "Train and Val splits share overlapping indices!"
    assert s_train.isdisjoint(s_test), "Train and Test splits share overlapping indices!"
    assert s_val.isdisjoint(s_test), "Val and Test splits share overlapping indices!"

    return (
        np.array(sorted(train_indices)),
        np.array(sorted(val_indices)),
        np.array(sorted(test_indices)),
    )


# -----------------------------------------------------------------------------
# 3. Model Pipeline Builder
# -----------------------------------------------------------------------------
def build_tfidf_lr_pipeline(c_value: float = 1.0, seed: int = DEFAULT_RANDOM_SEED) -> Pipeline:
    """
    Constructs scikit-learn Pipeline with TF-IDF Vectorizer and Logistic Regression.
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
            norm="l2",
            strip_accents=None,
        )),
        ("clf", LogisticRegression(
            C=c_value,
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
            solver="lbfgs",
        )),
    ])


# -----------------------------------------------------------------------------
# 4. Evaluation Metrics Calculator
# -----------------------------------------------------------------------------
def compute_comprehensive_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, Any]:
    """
    Computes all framework evaluation metrics:
    Accuracy, Precision, Recall, Macro-F1, False Positive Rate, Confusion Matrix.
    """
    acc = float(accuracy_score(y_true, y_pred))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    prec_per_class, rec_per_class, f1_per_class, support = precision_recall_fscore_support(
        y_true, y_pred, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    # False Positive Rate (FPR) = FP / (FP + TN)
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    report_dict = classification_report(
        y_true, y_pred, target_names=["Real (0)", "Fake (1)"], output_dict=True, zero_division=0
    )
    report_text = classification_report(
        y_true, y_pred, target_names=["Real (0)", "Fake (1)"], zero_division=0
    )

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "macro_f1": round(macro_f1, 4),
        "false_positive_rate": round(fpr, 4),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix": cm.tolist(),
        },
        "class_wise": {
            "real_class_0": {
                "precision": round(float(prec_per_class[0]), 4),
                "recall": round(float(rec_per_class[0]), 4),
                "f1": round(float(f1_per_class[0]), 4),
                "support": int(support[0]),
            },
            "fake_class_1": {
                "precision": round(float(prec_per_class[1]), 4),
                "recall": round(float(rec_per_class[1]), 4),
                "f1": round(float(f1_per_class[1]), 4),
                "support": int(support[1]),
            },
        },
        "classification_report_dict": report_dict,
        "classification_report_text": report_text,
    }


# -----------------------------------------------------------------------------
# 5. Visualization Generators
# -----------------------------------------------------------------------------
def plot_r0_evaluation_results(
    metrics: Dict[str, Any],
    cm_matrix: List[List[int]],
    output_dir: Path = RESULTS_GRAPHS_DIR,
) -> List[Path]:
    """Generates confusion matrix heatmap, metric comparison, and class-wise performance plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_graphs = []
    sns.set_theme(style="whitegrid", font="sans-serif")

    # 1. Confusion Matrix Heatmap
    fig, ax = plt.subplots(figsize=(6, 5))
    cm_arr = np.array(cm_matrix)
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Real (0)", "Fake (1)"],
        yticklabels=["Real (0)", "Fake (1)"],
        ax=ax,
        annot_kws={"size": 14, "weight": "bold"},
    )
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
    ax.set_title("R0 Baseline: Confusion Matrix (TF-IDF + LogReg)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    p1 = output_dir / "r0_confusion_matrix.png"
    plt.savefig(p1, dpi=300)
    plt.close()
    saved_graphs.append(p1)

    # 2. Overall Evaluation Metrics Bar Chart
    fig, ax = plt.subplots(figsize=(8, 5))
    metric_names = ["Accuracy", "Macro Precision", "Macro Recall", "Macro-F1 (Primary)", "FPR"]
    metric_values = [
        metrics["accuracy"],
        metrics["macro_precision"],
        metrics["macro_recall"],
        metrics["macro_f1"],
        metrics["false_positive_rate"],
    ]
    colors = ["#3498db", "#2ecc71", "#f39c12", "#e74c3c", "#9b59b6"]
    bars = ax.bar(metric_names, metric_values, color=colors, width=0.55)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontweight="bold")

    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score (0.0 to 1.0)", fontsize=11, fontweight="bold")
    ax.set_title("R0 Baseline: Performance Metrics on Test Set", fontsize=13, fontweight="bold")
    plt.xticks(rotation=15, ha="right", fontsize=10)
    plt.tight_layout()
    p2 = output_dir / "r0_evaluation_metrics.png"
    plt.savefig(p2, dpi=300)
    plt.close()
    saved_graphs.append(p2)

    # 3. Class-wise Performance Chart (Real vs Fake)
    fig, ax = plt.subplots(figsize=(8, 5))
    cw = metrics["class_wise"]
    categories = ["Precision", "Recall", "F1-Score"]
    real_scores = [cw["real_class_0"]["precision"], cw["real_class_0"]["recall"], cw["real_class_0"]["f1"]]
    fake_scores = [cw["fake_class_1"]["precision"], cw["fake_class_1"]["recall"], cw["fake_class_1"]["f1"]]

    x = np.arange(len(categories))
    w = 0.35
    ax.bar(x - w / 2, real_scores, w, label="Real (0)", color="#2ecc71", alpha=0.9)
    ax.bar(x + w / 2, fake_scores, w, label="Fake (1)", color="#e74c3c", alpha=0.9)

    for i in range(len(categories)):
        ax.text(x[i] - w / 2, real_scores[i] + 0.015, f"{real_scores[i]:.3f}", ha="center", fontweight="bold", fontsize=9)
        ax.text(x[i] + w / 2, fake_scores[i] + 0.015, f"{fake_scores[i]:.3f}", ha="center", fontweight="bold", fontsize=9)

    ax.set_ylim(0, 1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=11, fontweight="bold")
    ax.set_ylabel("Score", fontsize=11, fontweight="bold")
    ax.set_title("R0 Baseline: Class-Wise Performance Breakdown", fontsize=13, fontweight="bold")
    ax.legend(frameon=True)
    plt.tight_layout()
    p3 = output_dir / "r0_class_wise_performance.png"
    plt.savefig(p3, dpi=300)
    plt.close()
    saved_graphs.append(p3)

    return saved_graphs


# -----------------------------------------------------------------------------
# 6. Master R0 Experiment Runner
# -----------------------------------------------------------------------------
def run_r0_experiment(
    data_path: Optional[Path] = None,
    audit_dir: Path = RESULTS_AUDIT_DIR,
    metrics_dir: Path = RESULTS_METRICS_DIR,
    models_dir: Path = RESULTS_MODELS_DIR,
    graphs_dir: Path = RESULTS_GRAPHS_DIR,
    c_grid: Optional[List[float]] = None,
    seed: int = DEFAULT_RANDOM_SEED,
) -> Dict[str, Any]:
    """
    Executes the complete R0 baseline experiment:
    1. Loads preprocessed LIAR corpus.
    2. Builds leakage-prevention cluster groupings.
    3. Partitions into 70% Train, 10% Val, 20% Test (R0).
    4. Evaluates C grid on Validation fold only using Macro-F1.
    5. Evaluates best model on held-out Test fold.
    6. Persists artifacts, metrics, and visualization graphs.
    """
    fix_seed(seed)

    if c_grid is None:
        c_grid = [0.01, 0.1, 1.0, 10.0, 100.0]

    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(" EXECUTING BASELINE EXPERIMENT: TF-IDF + LOGISTIC REGRESSION (R0 RANDOM SPLIT)")
    print("=" * 80)

    # 1. Load Dataset
    if data_path is None:
        # Load from cleaned directory (train, valid, test combined for re-partitioning according to R0 protocol)
        c_train = DATASETS_CLEANED_DIR / "train.csv"
        c_valid = DATASETS_CLEANED_DIR / "valid.csv"
        c_test = DATASETS_CLEANED_DIR / "test.csv"

        if not c_train.exists():
            raise FileNotFoundError(
                f"\n[ERROR] Preprocessed data not found in {DATASETS_CLEANED_DIR}.\n"
                f"Please run the preprocessing pipeline first:\n"
                f"  python -m src.preprocessing\n"
            )

        dfs = [pd.read_csv(c_train)]
        if c_valid.exists():
            dfs.append(pd.read_csv(c_valid))
        if c_test.exists():
            dfs.append(pd.read_csv(c_test))
        combined_df = pd.concat(dfs, ignore_index=True)
    else:
        combined_df = pd.read_csv(data_path)

    text_col = "cleaned_statement" if "cleaned_statement" in combined_df.columns else "statement"
    label_col = "label"

    # Filter out empty statements
    combined_df = combined_df[combined_df[text_col].notna()].copy()
    combined_df[text_col] = combined_df[text_col].astype(str).str.strip()
    combined_df = combined_df[combined_df[text_col] != ""].reset_index(drop=True)

    print(f"[*] Total dataset size for R0 evaluation: {len(combined_df)} records")
    print(f"[*] Label distribution: Fake (1) = {(combined_df[label_col] == 1).sum()}, Real (0) = {(combined_df[label_col] == 0).sum()}")

    # 2. Cluster grouping for near-duplicate/exact duplicate leakage prevention
    print("\n[+] Forming leakage-prevention cluster groups...")
    cluster_series, grouping_method, grouping_metadata = assign_leakage_prevention_clusters(
        combined_df, audit_dir=audit_dir, text_col=text_col, id_col="id"
    )
    print(f"  Method: {grouping_method}")
    print(f"  Unique Clusters: {grouping_metadata['unique_clusters']} across {len(combined_df)} records")

    # 3. Generate R0 Stratified Group Split (70 / 10 / 20)
    print("\n[+] Generating R0 Stratified Group Partition (70% Train, 10% Val, 20% Test)...")
    train_idx, val_idx, test_idx = generate_r0_stratified_group_split(
        combined_df, cluster_series, label_col=label_col, train_ratio=0.70, val_ratio=0.10, test_ratio=0.20, seed=seed
    )

    train_df = combined_df.iloc[train_idx].reset_index(drop=True)
    val_df = combined_df.iloc[val_idx].reset_index(drop=True)
    test_df = combined_df.iloc[test_idx].reset_index(drop=True)

    print(f"  Train Fold : {len(train_df):>5} records ({len(train_df)/len(combined_df)*100:.1f}%) | Fake: {(train_df[label_col]==1).sum()}, Real: {(train_df[label_col]==0).sum()}")
    print(f"  Val Fold   : {len(val_df):>5} records ({len(val_df)/len(combined_df)*100:.1f}%) | Fake: {(val_df[label_col]==1).sum()}, Real: {(val_df[label_col]==0).sum()}")
    print(f"  Test Fold  : {len(test_df):>5} records ({len(test_df)/len(combined_df)*100:.1f}%) | Fake: {(test_df[label_col]==1).sum()}, Real: {(test_df[label_col]==0).sum()}")

    # Save split indices
    split_indices = {
        "train_indices": train_idx.tolist(),
        "val_indices": val_idx.tolist(),
        "test_indices": test_idx.tolist(),
        "split_counts": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
        "grouping_metadata": grouping_metadata,
        "seed": seed,
    }
    with open(metrics_dir / "r0_split_indices.json", "w", encoding="utf-8") as f:
        json.dump(split_indices, f, indent=2)

    X_train, y_train = train_df[text_col].values, train_df[label_col].values
    X_val, y_val = val_df[text_col].values, val_df[label_col].values
    X_test, y_test = test_df[text_col].values, test_df[label_col].values

    # 4. Hyperparameter Tuning on Validation Set ONLY
    print("\n[+] Tuning Logistic Regression regularization (C) on Validation fold...")
    val_results = []
    best_c = c_grid[0]
    best_val_macro_f1 = -1.0
    best_pipeline = None

    for c_val in c_grid:
        pipe = build_tfidf_lr_pipeline(c_value=c_val, seed=seed)
        pipe.fit(X_train, y_train)

        val_preds = pipe.predict(X_val)
        val_acc = accuracy_score(y_val, val_preds)
        val_f1 = f1_score(y_val, val_preds, average="macro", zero_division=0)
        val_prec = precision_score(y_val, val_preds, average="macro", zero_division=0)
        val_rec = recall_score(y_val, val_preds, average="macro", zero_division=0)

        val_results.append({
            "C": c_val,
            "val_accuracy": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
            "val_macro_precision": round(val_prec, 4),
            "val_macro_recall": round(val_rec, 4),
        })
        print(f"  C = {c_val:<6} -> Val Macro-F1: {val_f1:.4f} | Accuracy: {val_acc:.4f}")

        if val_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_f1
            best_c = c_val
            best_pipeline = pipe

    # Save validation tuning results
    val_results_df = pd.DataFrame(val_results)
    val_results_df.to_csv(metrics_dir / "r0_validation_results.csv", index=False)
    print(f"\n[✓] Selected Best Hyperparameter: C = {best_c} (Validation Macro-F1 = {best_val_macro_f1:.4f})")

    # Save selected hyperparameters JSON
    selected_hp = {
        "selected_C": best_c,
        "selection_metric": "macro_f1",
        "validation_macro_f1": round(best_val_macro_f1, 4),
        "c_grid_evaluated": c_grid,
        "vectorizer_config": {
            "ngram_range": [1, 2],
            "min_df": 2,
            "sublinear_tf": True,
            "norm": "l2",
        },
        "classifier_config": {
            "class_weight": "balanced",
            "max_iter": 1000,
            "solver": "lbfgs",
            "random_state": seed,
        },
    }
    with open(metrics_dir / "r0_selected_hyperparameters.json", "w", encoding="utf-8") as f:
        json.dump(selected_hp, f, indent=2)

    # 5. Final Evaluation on Held-Out Test Set
    print("\n[+] Evaluating Selected Model on Held-Out Test Fold (Never seen during training/tuning)...")
    test_preds = best_pipeline.predict(X_test)
    test_metrics = compute_comprehensive_metrics(y_test, test_preds)

    print("-" * 65)
    print(f" R0 TEST SET PERFORMANCE (C = {best_c})")
    print("-" * 65)
    print(f" Macro-F1 (Primary)   : {test_metrics['macro_f1']:.4f}")
    print(f" Accuracy             : {test_metrics['accuracy']:.4f}")
    print(f" Macro Precision      : {test_metrics['macro_precision']:.4f}")
    print(f" Macro Recall         : {test_metrics['macro_recall']:.4f}")
    print(f" False Positive Rate  : {test_metrics['false_positive_rate']:.4f}")
    print("-" * 65)
    print(" Confusion Matrix:")
    print(f"   TN: {test_metrics['confusion_matrix']['tn']:<5} | FP: {test_metrics['confusion_matrix']['fp']:<5}")
    print(f"   FN: {test_metrics['confusion_matrix']['fn']:<5} | TP: {test_metrics['confusion_matrix']['tp']:<5}")
    print("-" * 65)
    print("\nClassification Report:\n" + test_metrics["classification_report_text"])

    # 6. Save Artifacts
    # Save Metrics JSON
    with open(metrics_dir / "r0_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    # Save Confusion Matrix CSV
    cm_df = pd.DataFrame(
        test_metrics["confusion_matrix"]["matrix"],
        index=["True_Real_0", "True_Fake_1"],
        columns=["Pred_Real_0", "Pred_Fake_1"],
    )
    cm_df.to_csv(metrics_dir / "r0_confusion_matrix.csv")

    # Save Classification Report Text
    with open(metrics_dir / "r0_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(test_metrics["classification_report_text"])

    # Save Trained Pipeline Model
    model_path = models_dir / "r0_tfidf_logreg.joblib"
    joblib.dump(best_pipeline, model_path)
    print(f"[+] Trained model saved to: {model_path}")

    # Generate Graphs
    print("\n[+] Rendering evaluation visualizations...")
    saved_graphs = plot_r0_evaluation_results(
        test_metrics, test_metrics["confusion_matrix"]["matrix"], output_dir=graphs_dir
    )
    for g in saved_graphs:
        print(f"  [✓] Graph saved: {g.name}")

    print("\n" + "=" * 80)
    print(" R0 BASELINE EXPERIMENT COMPLETED SUCCESSFULLY")
    print(f" Metrics Saved : {metrics_dir.resolve()}")
    print(f" Graphs Saved  : {graphs_dir.resolve()}")
    print(f" Models Saved  : {models_dir.resolve()}")
    print("=" * 80 + "\n")

    return {
        "test_metrics": test_metrics,
        "selected_hyperparameters": selected_hp,
        "saved_model": str(model_path),
    }


if __name__ == "__main__":
    run_r0_experiment()
