"""
R2 Event-Disjoint Evaluation Module (TF-IDF + Logistic Regression on PHEME).

Executes:
1. Loads cleaned PHEME veracity records.
2. Invokes R2 Event-Disjoint Partitioning from 'src/splits.py'.
3. Verifies zero event overlap between Train, Val, and Test folds.
4. Tunes hyperparameter C in [0.01, 0.1, 1, 10, 100] on the Validation events ONLY.
5. Evaluates the final pipeline on held-out Test events.
6. Computes standard metrics (Macro-F1, Accuracy, Precision, Recall, FPR, Confusion Matrix).
7. Conducts valid intra-dataset Event Shift Degradation analysis against PHEME R0.
8. Exports metrics, confusion matrix, classification report, trained model, and publication plots.
"""

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

try:
    import joblib
except ImportError:
    import pickle as joblib

from src.config import (
    DEFAULT_RANDOM_SEED,
    RESULTS_GRAPHS_DIR,
    RESULTS_METRICS_DIR,
    RESULTS_MODELS_DIR,
)
from src.data.pheme_loader import (
    extract_and_load_pheme_dataset,
    save_prepared_pheme_datasets,
    CLEANED_PHEME_DIR,
)
from src.models_lr import build_tfidf_lr_pipeline, compute_comprehensive_metrics
from src.splits import create_event_disjoint_split, save_split_artifacts
from src.utils.seed import fix_seed


# -----------------------------------------------------------------------------
# 1. Plotting Utilities for R2 Event Evaluation
# -----------------------------------------------------------------------------
def plot_r2_event_evaluation_results(
    test_metrics: Dict[str, Any],
    verification_report: Dict[str, Any],
    event_dist_df: pd.DataFrame,
    output_dir: Path = RESULTS_GRAPHS_DIR,
) -> List[Path]:
    """Generates confusion matrix, evaluation metrics, class-wise, and event distribution charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_graphs = []
    sns.set_theme(style="whitegrid", font="sans-serif")

    # 1. Confusion Matrix Heatmap
    fig, ax = plt.subplots(figsize=(6, 5))
    cm_arr = np.array(test_metrics["confusion_matrix"]["matrix"])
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
    ax.set_title("R2 Event-Disjoint: Confusion Matrix (TF-IDF + LogReg)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    p1 = output_dir / "r2_confusion_matrix.png"
    plt.savefig(p1, dpi=300)
    plt.close()
    saved_graphs.append(p1)

    # 2. Overall Evaluation Metrics Bar Chart
    fig, ax = plt.subplots(figsize=(8, 5))
    metric_names = ["Accuracy", "Macro Precision", "Macro Recall", "Macro-F1 (Primary)", "FPR"]
    metric_values = [
        test_metrics["accuracy"],
        test_metrics["macro_precision"],
        test_metrics["macro_recall"],
        test_metrics["macro_f1"],
        test_metrics["false_positive_rate"],
    ]
    colors = ["#3498db", "#2ecc71", "#f39c12", "#e74c3c", "#9b59b6"]
    bars = ax.bar(metric_names, metric_values, color=colors, width=0.55)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontweight="bold")

    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score (0.0 to 1.0)", fontsize=11, fontweight="bold")
    ax.set_title("R2 Event-Disjoint: Test Performance on Unseen Events", fontsize=13, fontweight="bold")
    plt.xticks(rotation=15, ha="right", fontsize=10)
    plt.tight_layout()
    p2 = output_dir / "r2_evaluation_metrics.png"
    plt.savefig(p2, dpi=300)
    plt.close()
    saved_graphs.append(p2)

    # 3. Class-wise Performance Chart
    fig, ax = plt.subplots(figsize=(8, 5))
    cw = test_metrics["class_wise"]
    categories = ["Precision", "Recall", "F1-Score"]
    real_scores = [cw["real_class_0"]["precision"], cw["real_class_0"]["recall"], cw["real_class_0"]["f1"]]
    fake_scores = [cw["fake_class_1"]["precision"], cw["fake_class_1"]["recall"], cw["fake_class_1"]["f1"]]

    x = np.arange(len(categories))
    w = 0.35
    ax.bar(x - w / 2, real_scores, w, label="Real (0 - True Rumours)", color="#2ecc71", alpha=0.9)
    ax.bar(x + w / 2, fake_scores, w, label="Fake (1 - False Rumours)", color="#e74c3c", alpha=0.9)

    for i in range(len(categories)):
        ax.text(x[i] - w / 2, real_scores[i] + 0.015, f"{real_scores[i]:.3f}", ha="center", fontweight="bold", fontsize=9)
        ax.text(x[i] + w / 2, fake_scores[i] + 0.015, f"{fake_scores[i]:.3f}", ha="center", fontweight="bold", fontsize=9)

    ax.set_ylim(0, 1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=11, fontweight="bold")
    ax.set_ylabel("Score", fontsize=11, fontweight="bold")
    ax.set_title("R2 Event-Disjoint: Class-Wise Performance Breakdown", fontsize=13, fontweight="bold")
    ax.legend(frameon=True)
    plt.tight_layout()
    p3 = output_dir / "r2_class_wise_performance.png"
    plt.savefig(p3, dpi=300)
    plt.close()
    saved_graphs.append(p3)

    # 4. Event Distribution & Disjoint Fold Assignment Chart
    fig, ax = plt.subplots(figsize=(10, 6))
    fold_colors = {"train": "#3498db", "val": "#f39c12", "test": "#e74c3c"}

    event_names = [e.replace("-", "\n") for e in event_dist_df["event"]]
    bars = ax.bar(
        event_names,
        event_dist_df["total_records"],
        color=[fold_colors[f] for f in event_dist_df["assigned_fold"]],
        alpha=0.9,
    )

    for bar, fake_ratio in zip(bars, event_dist_df["fake_ratio"]):
        yval = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + 5,
            f"{int(yval)}\n({fake_ratio*100:.0f}% F)",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#3498db", label="Train Fold (~70%)"),
        Patch(facecolor="#f39c12", label="Val Fold (~10%)"),
        Patch(facecolor="#e74c3c", label="Test Fold (~20%)"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=True)
    ax.set_ylabel("Total Source Tweets", fontsize=11, fontweight="bold")
    ax.set_title("R2 Protocol: Verified Event-Disjoint Fold Allocations", fontsize=13, fontweight="bold")
    plt.tight_layout()
    p4 = output_dir / "r2_event_distribution.png"
    plt.savefig(p4, dpi=300)
    plt.close()
    saved_graphs.append(p4)

    return saved_graphs


# -----------------------------------------------------------------------------
# 2. Master R2 Experiment Runner
# -----------------------------------------------------------------------------
def run_r2_experiment(
    c_grid: Optional[List[float]] = None,
    seed: int = DEFAULT_RANDOM_SEED,
    metrics_dir: Path = RESULTS_METRICS_DIR,
    models_dir: Path = RESULTS_MODELS_DIR,
    graphs_dir: Path = RESULTS_GRAPHS_DIR,
) -> Dict[str, Any]:
    """
    Executes the full R2 Event-Disjoint experiment pipeline on the PHEME dataset.
    """
    fix_seed(seed)

    if c_grid is None:
        c_grid = [0.01, 0.1, 1.0, 10.0, 100.0]

    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(" EXECUTING R2: EVENT-DISJOINT EVALUATION ON PHEME DATASET")
    print("=" * 80)

    # 1. Load or prepare PHEME dataset
    cleaned_file = CLEANED_PHEME_DIR / "pheme_cleaned.csv"
    if not cleaned_file.exists():
        df_inc, df_exc, pheme_summary = extract_and_load_pheme_dataset()
        save_prepared_pheme_datasets(df_inc, df_exc)
    else:
        df_inc = pd.read_csv(cleaned_file)

    text_col = "cleaned_statement" if "cleaned_statement" in df_inc.columns else "statement"
    label_col = "label"

    print(f"[*] Total included rumour records: {len(df_inc)}")
    print(f"[*] Label distribution: Real (0) = {(df_inc[label_col]==0).sum()}, Fake (1) = {(df_inc[label_col]==1).sum()}")
    print(f"[*] Total verified events: {df_inc['event'].nunique()}")

    # 2. Create Event-Disjoint Split
    print("\n[+] Creating R2 Event-Disjoint Partition (~70% Train, ~10% Val, ~20% Test)...")
    train_idx, val_idx, test_idx, verification_report = create_event_disjoint_split(
        df_inc, event_col="event", label_col=label_col, target_ratios=(0.70, 0.10, 0.20), seed=seed
    )

    # Save split artifacts
    split_paths = save_split_artifacts(
        df_inc, train_idx, val_idx, test_idx, verification_report, output_dir=metrics_dir
    )
    event_dist_df = pd.read_csv(split_paths["distribution"])

    train_df = df_inc.iloc[train_idx].reset_index(drop=True)
    val_df = df_inc.iloc[val_idx].reset_index(drop=True)
    test_df = df_inc.iloc[test_idx].reset_index(drop=True)

    alloc = verification_report["event_allocation"]
    print(f"\n--- Event Allocation Summary ---")
    print(f"  Train Events ({len(alloc['train_events'])}): {alloc['train_events']}")
    print(f"    Records: {len(train_df):>4} ({len(train_df)/len(df_inc)*100:.1f}%) | Real: {(train_df[label_col]==0).sum()}, Fake: {(train_df[label_col]==1).sum()}")
    print(f"  Val Events   ({len(alloc['val_events'])}): {alloc['val_events']}")
    print(f"    Records: {len(val_df):>4} ({len(val_df)/len(df_inc)*100:.1f}%) | Real: {(val_df[label_col]==0).sum()}, Fake: {(val_df[label_col]==1).sum()}")
    print(f"  Test Events  ({len(alloc['test_events'])}): {alloc['test_events']}")
    print(f"    Records: {len(test_df):>4} ({len(test_df)/len(df_inc)*100:.1f}%) | Real: {(test_df[label_col]==0).sum()}, Fake: {(test_df[label_col]==1).sum()}")

    # Event overlap verification display
    overlaps = verification_report["event_overlaps"]
    print(f"\n--- Overlap Verification Check ---")
    print(f"  Train-Val Event Overlap : {overlaps['train_val_overlap_count']} (Expected: 0)")
    print(f"  Train-Test Event Overlap: {overlaps['train_test_overlap_count']} (Expected: 0)")
    print(f"  Val-Test Event Overlap  : {overlaps['val_test_overlap_count']} (Expected: 0)")
    print(f"  Status: {verification_report['verification_status']}")

    X_train, y_train = train_df[text_col].values, train_df[label_col].values
    X_val, y_val = val_df[text_col].values, val_df[label_col].values
    X_test, y_test = test_df[text_col].values, test_df[label_col].values

    # 3. Hyperparameter Selection on Validation Events ONLY
    print("\n[+] Tuning Logistic Regression C on Validation Events fold...")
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
            "val_accuracy": round(float(val_acc), 4),
            "val_macro_f1": round(float(val_f1), 4),
            "val_macro_precision": round(float(val_prec), 4),
            "val_macro_recall": round(float(val_rec), 4),
        })
        print(f"  C = {c_val:<6} -> Val Macro-F1: {val_f1:.4f} | Accuracy: {val_acc:.4f}")

        if val_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_f1
            best_c = c_val
            best_pipeline = pipe

    val_results_df = pd.DataFrame(val_results)
    val_results_df.to_csv(metrics_dir / "r2_validation_results.csv", index=False)
    print(f"\n[✓] Selected Best Hyperparameter: C = {best_c} (Validation Macro-F1 = {best_val_macro_f1:.4f})")

    # Save selected hyperparameters JSON
    selected_hp = {
        "selected_C": best_c,
        "selection_metric": "macro_f1",
        "validation_macro_f1": round(float(best_val_macro_f1), 4),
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
    with open(metrics_dir / "r2_selected_hyperparameters.json", "w", encoding="utf-8") as f:
        json.dump(selected_hp, f, indent=2)

    # 4. Final Evaluation on Held-Out Test Events
    print("\n[+] Evaluating Model on Unseen Test Events Fold (Never seen during training/tuning)...")
    test_preds = best_pipeline.predict(X_test)
    test_metrics = compute_comprehensive_metrics(y_test, test_preds)

    print("-" * 65)
    print(f" R2 EVENT-DISJOINT TEST PERFORMANCE (C = {best_c})")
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

    # 5. Scientific Intra-Dataset Comparison: PHEME R0 vs PHEME R2
    print("\n[+] Computing PHEME R0 (Random Split) baseline for valid Event Shift Degradation comparison...")
    from sklearn.model_selection import train_test_split
    p_train_df, p_test_df = train_test_split(
        df_inc, test_size=0.20, stratify=df_inc[label_col], random_state=seed
    )
    p_tr_df, p_va_df = train_test_split(
        p_train_df, test_size=0.125, stratify=p_train_df[label_col], random_state=seed  # 0.125 * 0.8 = 0.10
    )

    r0_pheme_pipe = build_tfidf_lr_pipeline(c_value=best_c, seed=seed)
    r0_pheme_pipe.fit(p_tr_df[text_col].values, p_tr_df[label_col].values)
    r0_pheme_preds = r0_pheme_pipe.predict(p_test_df[text_col].values)
    r0_pheme_f1 = f1_score(p_test_df[label_col].values, r0_pheme_preds, average="macro", zero_division=0)
    r0_pheme_acc = accuracy_score(p_test_df[label_col].values, r0_pheme_preds)

    abs_degradation = r0_pheme_f1 - test_metrics["macro_f1"]
    rel_degradation = (abs_degradation / r0_pheme_f1) * 100 if r0_pheme_f1 > 0 else 0.0

    print("-" * 65)
    print(" SCIENTIFIC EVENT SHIFT DEGRADATION ANALYSIS (PHEME)")
    print("-" * 65)
    print(f" PHEME R0 (Random Split IID) Macro-F1     : {r0_pheme_f1:.4f} (Acc: {r0_pheme_acc:.4f})")
    print(f" PHEME R2 (Event-Disjoint OOD) Macro-F1   : {test_metrics['macro_f1']:.4f} (Acc: {test_metrics['accuracy']:.4f})")
    print(f" Absolute Event Degradation (R0 - R2)     : {abs_degradation:.4f}")
    print(f" Relative Event Degradation               : {rel_degradation:.2f}%")
    print("-" * 65)
    print(" Research Integrity Note:")
    print("   LIAR R0 (0.6167) is NOT directly comparable for degradation calculations")
    print("   because LIAR contains political speech while PHEME contains Twitter rumors.")
    print("   Event shift degradation is rigorously measured within PHEME (R0 vs R2).")
    print("-" * 65)

    # 6. Save Artifacts
    # Save Metrics JSON
    test_metrics["research_comparison"] = {
        "pheme_r0_random_macro_f1": round(float(r0_pheme_f1), 4),
        "pheme_r0_random_accuracy": round(float(r0_pheme_acc), 4),
        "pheme_r2_event_macro_f1": round(float(test_metrics["macro_f1"]), 4),
        "pheme_r2_event_accuracy": round(float(test_metrics["accuracy"]), 4),
        "absolute_event_degradation": round(float(abs_degradation), 4),
        "relative_event_degradation_pct": round(float(rel_degradation), 2),
        "liar_r0_macro_f1_note": "LIAR R0 is 0.6167 on political statements; cross-dataset comparison omitted to prevent false degradation claims.",
    }
    with open(metrics_dir / "r2_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    # Save Confusion Matrix CSV
    cm_df = pd.DataFrame(
        test_metrics["confusion_matrix"]["matrix"],
        index=["True_Real_0", "True_Fake_1"],
        columns=["Pred_Real_0", "Pred_Fake_1"],
    )
    cm_df.to_csv(metrics_dir / "r2_confusion_matrix.csv")

    # Save Classification Report Text
    with open(metrics_dir / "r2_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(test_metrics["classification_report_text"])

    # Save Trained Model
    model_path = models_dir / "r2_tfidf_logreg.joblib"
    joblib.dump(best_pipeline, model_path)
    print(f"\n[+] Trained model saved to: {model_path}")

    # Generate Graphs
    print("\n[+] Rendering evaluation visualizations...")
    saved_graphs = plot_r2_event_evaluation_results(
        test_metrics, verification_report, event_dist_df, output_dir=graphs_dir
    )
    for g in saved_graphs:
        print(f"  [✓] Graph saved: {g.name}")

    print("\n" + "=" * 80)
    print(" R2 EVENT-DISJOINT EVALUATION COMPLETED SUCCESSFULLY")
    print(f" Metrics Saved : {metrics_dir.resolve()}")
    print(f" Graphs Saved  : {graphs_dir.resolve()}")
    print(f" Models Saved  : {models_dir.resolve()}")
    print("=" * 80 + "\n")

    return {
        "test_metrics": test_metrics,
        "verification_report": verification_report,
        "saved_model": str(model_path),
    }


if __name__ == "__main__":
    run_r2_experiment()
