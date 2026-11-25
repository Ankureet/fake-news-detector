"""
R1 Source-Disjoint Evaluation Module (TF-IDF + Logistic Regression on LIAR).

Executes:
1. Loads full cleaned LIAR dataset.
2. Partitions records by speaker into Train (~70%), Val (~10%), and Test (~20%).
3. Enforces zero speaker overlap between Train, Val, and Test.
4. Tunes hyperparameter C in [0.01, 0.1, 1, 10, 100] on Validation fold only.
5. Evaluates on held-out Test speakers.
6. Computes standard metrics (Macro-F1, Accuracy, Precision, Recall, FPR, Confusion Matrix).
7. Compares against LIAR R0 baseline (source shift degradation).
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
    DATASETS_CLEANED_DIR,
    DEFAULT_RANDOM_SEED,
    RESULTS_GRAPHS_DIR,
    RESULTS_METRICS_DIR,
    RESULTS_MODELS_DIR,
)
from src.models_lr import build_tfidf_lr_pipeline, compute_comprehensive_metrics
from src.splits import create_source_disjoint_split, save_source_split_artifacts
from src.utils.seed import fix_seed


def plot_r1_source_evaluation_results(
    test_metrics: Dict[str, Any],
    verification_report: Dict[str, Any],
    output_dir: Path = RESULTS_GRAPHS_DIR,
) -> List[Path]:
    """Generates charts for R1 Source-Disjoint evaluation."""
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
    ax.set_title("R1 Source-Disjoint: Confusion Matrix (TF-IDF + LogReg)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    p1 = output_dir / "r1_confusion_matrix.png"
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
    ax.set_title("R1 Source-Disjoint: Test Performance on Unseen Speakers", fontsize=13, fontweight="bold")
    plt.xticks(rotation=15, ha="right", fontsize=10)
    plt.tight_layout()
    p2 = output_dir / "r1_evaluation_metrics.png"
    plt.savefig(p2, dpi=300)
    plt.close()
    saved_graphs.append(p2)

    return saved_graphs


def run_r1_experiment(
    c_grid: Optional[List[float]] = None,
    seed: int = DEFAULT_RANDOM_SEED,
    metrics_dir: Path = RESULTS_METRICS_DIR,
    models_dir: Path = RESULTS_MODELS_DIR,
    graphs_dir: Path = RESULTS_GRAPHS_DIR,
) -> Dict[str, Any]:
    """Executes R1 Source-Disjoint experiment pipeline on LIAR dataset."""
    fix_seed(seed)
    if c_grid is None:
        c_grid = [0.01, 0.1, 1.0, 10.0, 100.0]

    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(" EXECUTING R1: SOURCE-DISJOINT EVALUATION ON LIAR DATASET")
    print("=" * 80)

    # 1. Load LIAR
    train_path = DATASETS_CLEANED_DIR / "train.csv"
    val_path = DATASETS_CLEANED_DIR / "val.csv"
    test_path = DATASETS_CLEANED_DIR / "test.csv"

    dfs = [pd.read_csv(p) for p in [train_path, val_path, test_path] if p.exists()]
    df = pd.concat(dfs, ignore_index=True)

    text_col = "cleaned_statement" if "cleaned_statement" in df.columns else "statement"
    label_col = "label"

    print(f"[*] Total LIAR records: {len(df)}")
    print(f"[*] Total unique speakers: {df['speaker'].nunique()}")

    # 2. Source-Disjoint Split
    train_idx, val_idx, test_idx, verification_report = create_source_disjoint_split(
        df, source_col="speaker", label_col=label_col, target_ratios=(0.70, 0.10, 0.20), seed=seed
    )

    save_source_split_artifacts(
        df, train_idx, val_idx, test_idx, verification_report, source_col="speaker", output_dir=metrics_dir
    )

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    f_stats = verification_report["fold_statistics"]
    print(f"\n--- Source Allocation Summary ---")
    print(f"  Train : {len(train_df):>5} records ({f_stats['train']['ratio']*100:.1f}%) | {f_stats['train']['speakers_count']} speakers | Real: {f_stats['train']['real_count (0)']}, Fake: {f_stats['train']['fake_count (1)']}")
    print(f"  Val   : {len(val_df):>5} records ({f_stats['val']['ratio']*100:.1f}%) | {f_stats['val']['speakers_count']} speakers | Real: {f_stats['val']['real_count (0)']}, Fake: {f_stats['val']['fake_count (1)']}")
    print(f"  Test  : {len(test_df):>5} records ({f_stats['test']['ratio']*100:.1f}%) | {f_stats['test']['speakers_count']} speakers | Real: {f_stats['test']['real_count (0)']}, Fake: {f_stats['test']['fake_count (1)']}")

    X_train, y_train = train_df[text_col].values, train_df[label_col].values
    X_val, y_val = val_df[text_col].values, val_df[label_col].values
    X_test, y_test = test_df[text_col].values, test_df[label_col].values

    # 3. Hyperparameter Tuning
    print("\n[+] Tuning Logistic Regression C on Validation Speakers fold...")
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
    val_results_df.to_csv(metrics_dir / "r1_validation_results.csv", index=False)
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
    with open(metrics_dir / "r1_selected_hyperparameters.json", "w", encoding="utf-8") as f:
        json.dump(selected_hp, f, indent=2)

    # 4. Evaluate on Test Speakers
    print("\n[+] Evaluating Model on Unseen Speakers Test Fold...")
    test_preds = best_pipeline.predict(X_test)
    test_metrics = compute_comprehensive_metrics(y_test, test_preds)

    print("-" * 65)
    print(f" R1 SOURCE-DISJOINT TEST PERFORMANCE (C = {best_c})")
    print("-" * 65)
    print(f" Macro-F1 (Primary)   : {test_metrics['macro_f1']:.4f}")
    print(f" Accuracy             : {test_metrics['accuracy']:.4f}")
    print(f" Macro Precision      : {test_metrics['macro_precision']:.4f}")
    print(f" Macro Recall         : {test_metrics['macro_recall']:.4f}")
    print(f" False Positive Rate  : {test_metrics['false_positive_rate']:.4f}")
    print("-" * 65)

    # 5. Intra-dataset Degradation (LIAR R0 vs R1)
    r0_metrics_file = metrics_dir / "r0_metrics.json"
    liar_r0_f1 = 0.6167
    liar_r0_acc = 0.6172
    if r0_metrics_file.exists():
        try:
            with open(r0_metrics_file, "r", encoding="utf-8") as f:
                r0_data = json.load(f)
            liar_r0_f1 = r0_data.get("macro_f1", liar_r0_f1)
            liar_r0_acc = r0_data.get("accuracy", liar_r0_acc)
        except Exception:
            pass

    abs_deg_vs_r0 = liar_r0_f1 - test_metrics["macro_f1"]
    rel_deg_vs_r0 = (abs_deg_vs_r0 / liar_r0_f1) * 100 if liar_r0_f1 > 0 else 0.0

    research_comparison = {
        "dataset": "LIAR",
        "liar_r0_random_macro_f1": round(float(liar_r0_f1), 4),
        "liar_r0_random_accuracy": round(float(liar_r0_acc), 4),
        "liar_r1_source_macro_f1": round(float(test_metrics["macro_f1"]), 4),
        "liar_r1_source_accuracy": round(float(test_metrics["accuracy"]), 4),
        "degradation_vs_r0": {
            "absolute_macro_f1_drop": round(float(abs_deg_vs_r0), 4),
            "relative_macro_f1_drop_pct": round(float(rel_deg_vs_r0), 2),
            "absolute_accuracy_drop": round(float(liar_r0_acc - test_metrics["accuracy"]), 4),
        },
    }
    test_metrics["research_comparison"] = research_comparison

    # 6. Save Artifacts
    with open(metrics_dir / "r1_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    cm_df = pd.DataFrame(
        test_metrics["confusion_matrix"]["matrix"],
        index=["True_Real_0", "True_Fake_1"],
        columns=["Pred_Real_0", "Pred_Fake_1"],
    )
    cm_df.to_csv(metrics_dir / "r1_confusion_matrix.csv")

    with open(metrics_dir / "r1_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(test_metrics["classification_report_text"])

    model_path = models_dir / "r1_tfidf_logreg.joblib"
    joblib.dump(best_pipeline, model_path)

    saved_graphs = plot_r1_source_evaluation_results(
        test_metrics, verification_report, output_dir=graphs_dir
    )

    print("\n" + "=" * 80)
    print(" R1 SOURCE-DISJOINT EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 80 + "\n")

    return {
        "test_metrics": test_metrics,
        "verification_report": verification_report,
        "saved_model": str(model_path),
    }


if __name__ == "__main__":
    run_r1_experiment()
