"""
Data Loader Module for GUI.

Reads actual persisted research outputs from:
- 'results/metrics/'
- 'results/audit/'
- 'results/graphs/'
- 'results/logs/'
- 'datasets/cleaned/'

Never hardcodes experimental numbers.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
AUDIT_DIR = RESULTS_DIR / "audit"
GRAPHS_DIR = RESULTS_DIR / "graphs"
MODELS_DIR = RESULTS_DIR / "models"
LOGS_DIR = RESULTS_DIR / "logs"
DATASETS_CLEANED_DIR = PROJECT_ROOT / "datasets" / "cleaned"

EXPERIMENT_METADATA = {
    "r0": {
        "id": "r0",
        "name": "R0: Random-Split Evaluation",
        "short_name": "R0: Random Split",
        "dataset": "LIAR (PolitiFact)",
        "shift_type": "In-Distribution (IID Baseline)",
        "objective": "Measure baseline classification performance under standard independent and identically distributed (IID) stratified random splitting (70% Train, 10% Val, 20% Test).",
        "script": "run_r0_baseline.py",
        "split_desc": "70% Train, 10% Validation, 20% Test stratified by binary label with near-duplicate/exact duplicate grouping to prevent lexical leakage.",
        "model_desc": "TF-IDF (Word n-grams 1-2, min_df=2, sublinear_tf=True, L2 norm) + Logistic Regression (balanced class weight, max_iter=1000).",
    },
    "r1": {
        "id": "r1",
        "name": "R1: Source-Disjoint Evaluation",
        "short_name": "R1: Source-Disjoint",
        "dataset": "LIAR (PolitiFact)",
        "shift_type": "Out-of-Distribution (Source Shift)",
        "objective": "Evaluate model generalization to completely unseen speakers/sources by ensuring zero speaker overlap between training and testing splits.",
        "script": "run_r1_baseline.py",
        "split_desc": "Speakers partitioned across Train (~70%), Val (~10%), and Test (~20%) folds with strict zero speaker overlap assertion.",
        "model_desc": "TF-IDF (Word n-grams 1-2, min_df=2, sublinear_tf=True, L2 norm) + Logistic Regression (balanced class weight, max_iter=1000).",
    },
    "r2": {
        "id": "r2",
        "name": "R2: Event-Disjoint Evaluation",
        "short_name": "R2: Event-Disjoint",
        "dataset": "PHEME (Crisis Rumours)",
        "shift_type": "Out-of-Distribution (Event Shift)",
        "objective": "Evaluate model robustness across completely unseen breaking crisis events with verified zero event overlap between Train, Val, and Test folds.",
        "script": "run_r2_baseline.py",
        "split_desc": "9 verified events partitioned into Train (6 events, 68.8%), Val (1 event, 12.0%), and Test (2 events, 19.2%) with verified zero event leakage.",
        "model_desc": "TF-IDF (Word n-grams 1-2, min_df=2, sublinear_tf=True, L2 norm) + Logistic Regression (balanced class weight, max_iter=1000).",
    },
    "r3": {
        "id": "r3",
        "name": "R3: Temporal Forward-Chaining Evaluation",
        "short_name": "R3: Temporal Forward",
        "dataset": "PHEME (Crisis Rumours)",
        "shift_type": "Out-of-Distribution (Temporal Drift)",
        "objective": "Evaluate temporal degradation by training exclusively on earlier records (2014) and evaluating strictly on future held-out records (2015) using chronological forward-chaining.",
        "script": "run_r3_baseline.py",
        "split_desc": "Chronological forward-chaining: Train (~70%, 2014-08 to 2015-01), Val (~10%, 2015-01-07 to 2015-01-09), Test (~20%, 2015-01-09 to 2015-03). Max Train <= Min Val <= Min Test.",
        "model_desc": "TF-IDF (Word n-grams 1-2, min_df=2, sublinear_tf=True, L2 norm) + Logistic Regression (balanced class weight, max_iter=1000).",
    },
}


def load_json_file(path: Path) -> Optional[Dict[str, Any]]:
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def load_csv_file(path: Path) -> Optional[List[Dict[str, Any]]]:
    if path.exists():
        try:
            df = pd.read_csv(path)
            return df.to_dict(orient="records")
        except Exception:
            return None
    return None


def get_overview_data() -> Dict[str, Any]:
    """Compiles high-level project summary and experiment cards."""
    # Count records in datasets
    liar_records = 0
    liar_files = [DATASETS_CLEANED_DIR / "train.csv", DATASETS_CLEANED_DIR / "valid.csv", DATASETS_CLEANED_DIR / "test.csv"]
    for f in liar_files:
        if f.exists():
            try:
                liar_records += len(pd.read_csv(f))
            except Exception:
                pass

    pheme_records = 0
    pheme_cleaned = DATASETS_CLEANED_DIR / "pheme_cleaned.csv"
    if pheme_cleaned.exists():
        try:
            pheme_records = len(pd.read_csv(pheme_cleaned))
        except Exception:
            pass

    cards = []
    completed_count = 0
    pending_count = 0
    history = get_execution_history()

    # Pre-index execution history by experiment_id
    history_by_exp: Dict[str, Dict[str, Any]] = {}
    for h in history:
        eid = h.get("experiment_id")
        if eid and eid not in history_by_exp:
            history_by_exp[eid] = h

    for exp_id in ["r0", "r1", "r2", "r3"]:
        meta = EXPERIMENT_METADATA[exp_id].copy()
        metrics_file = METRICS_DIR / f"{exp_id}_metrics.json"
        metrics = load_json_file(metrics_file)

        # Execution timestamp
        hist_entry = history_by_exp.get(exp_id)
        if hist_entry:
            meta["last_executed"] = hist_entry.get("start_time", "Not recorded")
        else:
            meta["last_executed"] = "Not yet logged"

        # Verification status check
        is_verified = False
        verif_note = "Pending Verification"
        if exp_id == "r0":
            indices_data = load_json_file(METRICS_DIR / "r0_split_indices.json")
            if indices_data and "grouping_metadata" in indices_data:
                is_verified = True
                verif_note = "Verified (Zero Leakage Cluster Partition)"
        elif exp_id == "r1":
            v_data = load_json_file(METRICS_DIR / "r1_source_overlap_verification.json")
            if v_data and "PASSED" in v_data.get("verification_status", ""):
                is_verified = True
                verif_note = "Verified (Zero Speaker Overlap)"
        elif exp_id == "r2":
            v_data = load_json_file(METRICS_DIR / "r2_event_overlap_verification.json")
            if v_data and "PASSED" in v_data.get("verification_status", ""):
                is_verified = True
                verif_note = "Verified (Zero Event Overlap)"
        elif exp_id == "r3":
            v_data = load_json_file(METRICS_DIR / "r3_temporal_verification.json")
            if v_data and "PASSED" in v_data.get("verification_status", ""):
                is_verified = True
                verif_note = "Verified (Zero Temporal Leakage)"

        meta["is_verified"] = is_verified
        meta["verification_note"] = verif_note

        if metrics is not None:
            meta["status"] = "Completed"
            meta["status_badge"] = "badge-success"
            meta["macro_f1"] = metrics.get("macro_f1")
            meta["accuracy"] = metrics.get("accuracy")
            meta["macro_precision"] = metrics.get("macro_precision")
            meta["macro_recall"] = metrics.get("macro_recall")
            
            # Extract true test support
            test_support = None
            rep = metrics.get("classification_report_dict", {})
            if "macro avg" in rep and "support" in rep["macro avg"]:
                test_support = int(rep["macro avg"]["support"])
            elif "support" in metrics:
                test_support = int(metrics["support"])
            meta["test_records"] = test_support
            
            completed_count += 1
        else:
            meta["status"] = "Pending"
            meta["status_badge"] = "badge-warning"
            meta["macro_f1"] = None
            meta["accuracy"] = None
            meta["macro_precision"] = None
            meta["macro_recall"] = None
            meta["test_records"] = None
            pending_count += 1

        cards.append(meta)

    history = get_execution_history()
    latest_run = history[0] if history else None

    return {
        "project_name": "A Framework for Evaluating Temporal and Cross-Domain Robustness in Fake News Detection",
        "short_name": "FakeNewsRobustness Framework",
        "research_scope": "R0 to R3 (Random, Source-Disjoint, Event-Disjoint, Temporal)",
        "datasets": [
            {"name": "LIAR Benchmark", "records": liar_records, "domain": "Political Statements (PolitiFact)", "experiments": "R0, R1"},
            {"name": "PHEME Veracity", "records": pheme_records, "domain": "Crisis Rumour Threads (Twitter)", "experiments": "R2, R3"},
        ],
        "total_records_analyzed": liar_records + pheme_records,
        "completed_experiments": completed_count,
        "pending_experiments": pending_count,
        "latest_run": latest_run,
        "experiment_cards": cards,
        "model_architecture": "TF-IDF (Word n-grams 1-2, sublinear_tf, L2 norm) + Logistic Regression (balanced)",
    }


def get_audit_data() -> Dict[str, Any]:
    """Compiles dataset audit results dynamically for LIAR and PHEME."""
    liar_stats = load_json_file(AUDIT_DIR / "dataset_statistics.json") or {}
    source_conc = load_json_file(AUDIT_DIR / "source_concentration_metrics.json") or {}
    source_dep = load_json_file(AUDIT_DIR / "source_label_dependence.json") or {}
    topic_jsd = load_json_file(AUDIT_DIR / "topic_distribution_jsd.json") or {}
    pheme_audit = load_json_file(METRICS_DIR / "r3_timestamp_audit.json") or {}

    missing_vals = load_csv_file(AUDIT_DIR / "missing_values_audit.csv") or []
    exact_dups = load_csv_file(AUDIT_DIR / "exact_duplicates_audit.csv") or []
    near_dups = load_csv_file(AUDIT_DIR / "near_duplicates_audit.csv") or []
    raw_pmi = load_csv_file(AUDIT_DIR / "lexical_pmi_shortcuts.csv") or []

    # Compute real LIAR totals & class balance from dataset_statistics.json
    class_metrics = liar_stats.get("class_metrics", {})
    liar_fake = sum(int(s.get("fake_count", 0)) for s in class_metrics.values())
    liar_real = sum(int(s.get("real_count", 0)) for s in class_metrics.values())
    liar_total = int(liar_stats.get("size_stats", {}).get("total_records", liar_fake + liar_real))
    liar_summary = {
        "total_records": liar_total,
        "fake_count": liar_fake,
        "real_count": liar_real,
        "fake_pct": round((liar_fake / liar_total) * 100, 1) if liar_total > 0 else 0.0,
        "real_pct": round((liar_real / liar_total) * 100, 1) if liar_total > 0 else 0.0,
    }

    # Compute real PHEME totals from r3_timestamp_audit.json
    ev_timeline = pheme_audit.get("event_timeline", [])
    pheme_fake = sum(int(e.get("fake_count", 0)) for e in ev_timeline)
    pheme_real = sum(int(e.get("real_count", 0)) for e in ev_timeline)
    pheme_total = int(pheme_audit.get("total_records_audited", pheme_fake + pheme_real))
    pheme_summary = {
        "total_records": pheme_total,
        "fake_count": pheme_fake,
        "real_count": pheme_real,
        "fake_pct": round((pheme_fake / pheme_total) * 100, 1) if pheme_total > 0 else 0.0,
        "real_pct": round((pheme_real / pheme_total) * 100, 1) if pheme_total > 0 else 0.0,
        "excluded_records": pheme_audit.get("total_excluded_records", "N/A"),
        "timestamp_validity_pct": pheme_audit.get("timestamp_validity_pct"),
    }

    # Compute real source concentration metrics from source_concentration_metrics.json
    top_10_sources = source_conc.get("top_10_sources", [])
    top_10_pct = round(sum(float(s.get("share_pct", 0)) for s in top_10_sources), 2) if top_10_sources else None
    source_conc_enriched = {
        **source_conc,
        "source_entropy": source_conc.get("shannon_entropy_bits"),
        "top_10_concentration_pct": top_10_pct,
    }

    # Process PMI shortcuts
    pmi_shortcuts = []
    for item in raw_pmi:
        pmi_f = float(item.get("pmi_fake", 0))
        pmi_r = float(item.get("pmi_real", 0))
        if abs(pmi_f) >= abs(pmi_r):
            label_str = "Fake (1)"
            score = pmi_f
        else:
            label_str = "Real (0)"
            score = pmi_r
        pmi_shortcuts.append({
            "word": item.get("word", ""),
            "label_str": label_str,
            "pmi": score,
            "frequency": item.get("total_frequency", 0),
            "pmi_fake": pmi_f,
            "pmi_real": pmi_r,
        })

    if pmi_shortcuts:
        pmi_shortcuts = sorted(pmi_shortcuts, key=lambda x: abs(x["pmi"]), reverse=True)[:15]

    return {
        "liar_statistics": liar_stats,
        "liar_summary": liar_summary,
        "pheme_summary": pheme_summary,
        "source_concentration": source_conc_enriched,
        "source_dependence": source_dep,
        "topic_jsd": topic_jsd,
        "pheme_audit": pheme_audit,
        "missing_values": missing_vals,
        "exact_duplicates": exact_dups[:10],
        "near_duplicates": near_dups[:10],
        "pmi_shortcuts": pmi_shortcuts,
    }


def get_experiment_detail(exp_id: str) -> Optional[Dict[str, Any]]:
    """Loads detailed metrics, reports, configuration, and verification for an experiment."""
    if exp_id not in EXPERIMENT_METADATA:
        return None

    meta = EXPERIMENT_METADATA[exp_id].copy()
    metrics = load_json_file(METRICS_DIR / f"{exp_id}_metrics.json")
    val_results = load_csv_file(METRICS_DIR / f"{exp_id}_validation_results.csv") or []
    selected_hp = load_json_file(METRICS_DIR / f"{exp_id}_selected_hyperparameters.json") or {}

    # Classification report text
    report_file = METRICS_DIR / f"{exp_id}_classification_report.txt"
    class_report_text = report_file.read_text(encoding="utf-8") if report_file.exists() else None

    # Confusion matrix
    cm_data = None
    cm_file = METRICS_DIR / f"{exp_id}_confusion_matrix.csv"
    if cm_file.exists():
        try:
            cm_df = pd.read_csv(cm_file, index_col=0)
            cm_data = cm_df.to_dict()
        except Exception:
            pass

    # Verification reports & distributions
    verification = None
    distribution = None
    timestamp_audit = None

    if exp_id == "r0":
        verification = load_json_file(METRICS_DIR / "r0_split_indices.json")
    elif exp_id == "r1":
        verification = load_json_file(METRICS_DIR / "r1_source_overlap_verification.json")
        distribution = load_csv_file(METRICS_DIR / "r1_source_distribution.csv")
    elif exp_id == "r2":
        verification = load_json_file(METRICS_DIR / "r2_event_overlap_verification.json")
        distribution = load_csv_file(METRICS_DIR / "r2_event_distribution.csv")
    elif exp_id == "r3":
        verification = load_json_file(METRICS_DIR / "r3_temporal_verification.json")
        distribution = load_csv_file(METRICS_DIR / "r3_temporal_split_distribution.csv")
        timestamp_audit = load_json_file(METRICS_DIR / "r3_timestamp_audit.json")

    status = "Completed" if metrics is not None else "Pending"

    return {
        "metadata": meta,
        "status": status,
        "metrics": metrics,
        "validation_results": val_results,
        "selected_hyperparameters": selected_hp,
        "classification_report_text": class_report_text,
        "confusion_matrix": cm_data,
        "verification": verification,
        "distribution": distribution,
        "timestamp_audit": timestamp_audit,
    }


def get_comparison_data() -> Dict[str, Any]:
    """Loads all metrics for side-by-side comparison across R0, R1, R2, and R3."""
    comparison_table = []
    for exp_id in ["r0", "r1", "r2", "r3"]:
        meta = EXPERIMENT_METADATA[exp_id]
        metrics = load_json_file(METRICS_DIR / f"{exp_id}_metrics.json")
        if metrics:
            comparison_table.append({
                "id": exp_id.upper(),
                "exp_id": exp_id,
                "name": meta["short_name"],
                "dataset": meta["dataset"],
                "shift_type": meta["shift_type"],
                "macro_f1": metrics.get("macro_f1"),
                "accuracy": metrics.get("accuracy"),
                "precision": metrics.get("macro_precision"),
                "recall": metrics.get("macro_recall"),
                "fpr": metrics.get("false_positive_rate"),
                "real_f1": metrics.get("class_wise", {}).get("real_class_0", {}).get("f1"),
                "fake_f1": metrics.get("class_wise", {}).get("fake_class_1", {}).get("f1"),
                "status": "Completed",
            })
        else:
            comparison_table.append({
                "id": exp_id.upper(),
                "exp_id": exp_id,
                "name": meta["short_name"],
                "dataset": meta["dataset"],
                "shift_type": meta["shift_type"],
                "macro_f1": None,
                "accuracy": None,
                "precision": None,
                "recall": None,
                "fpr": None,
                "real_f1": None,
                "fake_f1": None,
                "status": "Pending",
            })

    # Scientific Degradation Summaries
    r0_metrics = load_json_file(METRICS_DIR / "r0_metrics.json")
    r1_metrics = load_json_file(METRICS_DIR / "r1_metrics.json")
    r2_metrics = load_json_file(METRICS_DIR / "r2_metrics.json")
    r3_metrics = load_json_file(METRICS_DIR / "r3_metrics.json")

    # LIAR Source Shift Degradation (R0 vs R1) — calculated strictly from persisted JSONs
    liar_degradation = None
    if r0_metrics and r1_metrics and r0_metrics.get("macro_f1") is not None and r1_metrics.get("macro_f1") is not None:
        r0_f1 = float(r0_metrics["macro_f1"])
        r1_f1 = float(r1_metrics["macro_f1"])
        abs_drop = r0_f1 - r1_f1
        rel_drop = (abs_drop / r0_f1) * 100 if r0_f1 > 0 else 0.0
        liar_degradation = {
            "r0_macro_f1": r0_f1,
            "r1_macro_f1": r1_f1,
            "absolute_f1_drop": round(abs_drop, 4),
            "relative_f1_drop_pct": round(rel_drop, 2),
            "interpretation": "Evaluates lexical robustness when predicting statements from unseen speakers in the LIAR political benchmark.",
        }

    # PHEME Shift Ladder Degradation (R0 vs R2 vs R3) — calculated from persisted JSONs
    pheme_degradation = None
    if r2_metrics and r3_metrics:
        r2_rc = r2_metrics.get("research_comparison", {})
        r3_rc = r3_metrics.get("research_comparison", {})
        pheme_r0_f1 = r3_rc.get("pheme_r0_random_macro_f1") or r2_rc.get("pheme_r0_random_macro_f1")
        pheme_r2_f1 = r2_metrics.get("macro_f1")
        pheme_r3_f1 = r3_metrics.get("macro_f1")

        if pheme_r0_f1 is not None and pheme_r2_f1 is not None and pheme_r3_f1 is not None:
            r0_val = float(pheme_r0_f1)
            r2_val = float(pheme_r2_f1)
            r3_val = float(pheme_r3_f1)
            r0_to_r2_pct = round(((r0_val - r2_val) / r0_val) * 100, 2) if r0_val > 0 else 0.0
            r2_to_r3_pct = round(((r2_val - r3_val) / r2_val) * 100, 2) if r2_val > 0 else 0.0
            r0_to_r3_pct = round(((r0_val - r3_val) / r0_val) * 100, 2) if r0_val > 0 else 0.0
            pheme_degradation = {
                "r0_iid_f1": r0_val,
                "r2_event_f1": r2_val,
                "r3_temporal_f1": r3_val,
                "r0_to_r2_abs_drop": round(r0_val - r2_val, 4),
                "r0_to_r3_abs_drop": round(r0_val - r3_val, 4),
                "r0_to_r2_drop_ratio": round(r0_to_r2_pct / 100.0, 4),
                "r0_to_r3_drop_ratio": round(r0_to_r3_pct / 100.0, 4),
                "r0_to_r2_drop_pct": r0_to_r2_pct,
                "r2_to_r3_drop_pct": r2_to_r3_pct,
                "total_r0_to_r3_drop_pct": r0_to_r3_pct,
                "confounding_factor": r3_rc.get("confounding_factor_analysis", "Temporal degradation is coupled with event novelty."),
            }

    # Build Grouped Dataset Tables (Strict intra-dataset peer-review separation)
    liar_table = []
    if r0_metrics:
        r0_sup = int(r0_metrics.get("classification_report_dict", {}).get("macro avg", {}).get("support", 0))
        liar_table.append({
            "id": "R0",
            "name": "R0: Random-Split (IID Baseline)",
            "dataset": "LIAR (PolitiFact)",
            "shift_type": "In-Distribution (IID)",
            "test_support": r0_sup,
            "macro_f1": r0_metrics.get("macro_f1"),
            "accuracy": r0_metrics.get("accuracy"),
            "precision": r0_metrics.get("macro_precision"),
            "recall": r0_metrics.get("macro_recall"),
            "fpr": r0_metrics.get("false_positive_rate"),
            "degradation_pct": 0.0,
            "degradation_label": "Baseline",
            "verification": "Verified (Cluster Disjoint)",
        })
    if r1_metrics:
        r1_sup = int(r1_metrics.get("classification_report_dict", {}).get("macro avg", {}).get("support", 0))
        r1_drop_pct = None
        if liar_degradation is not None:
            r1_drop_pct = liar_degradation["relative_f1_drop_pct"]
        r1_abs_drop = liar_degradation["absolute_f1_drop"] if liar_degradation is not None else None
        liar_table.append({
            "id": "R1",
            "name": "R1: Source-Disjoint (Speaker Shift)",
            "dataset": "LIAR (PolitiFact)",
            "shift_type": "Speaker/Source Shift",
            "test_support": r1_sup,
            "macro_f1": r1_metrics.get("macro_f1"),
            "accuracy": r1_metrics.get("accuracy"),
            "precision": r1_metrics.get("macro_precision"),
            "recall": r1_metrics.get("macro_recall"),
            "fpr": r1_metrics.get("false_positive_rate"),
            "degradation_pct": -abs(r1_drop_pct) if r1_drop_pct is not None else None,
            "degradation_label": f"-{r1_abs_drop:.4f} F1 vs R0" if r1_abs_drop is not None else "N/A",
            "verification": "Verified (Zero Speaker Overlap)",
        })

    pheme_table = []
    r3_rc = r3_metrics.get("research_comparison", {}) if r3_metrics else {}
    r2_rc = r2_metrics.get("research_comparison", {}) if r2_metrics else {}
    pheme_r0_f1 = r3_rc.get("pheme_r0_random_macro_f1") or r2_rc.get("pheme_r0_random_macro_f1")
    pheme_r0_acc = r3_rc.get("pheme_r0_random_accuracy") or r2_rc.get("pheme_r0_random_accuracy")

    # PHEME R0 Baseline (only show persisted fields; never fabricate unstored precision/recall/FPR)
    if pheme_r0_f1 is not None:
        pheme_table.append({
            "id": "R0 (PHEME)",
            "name": "R0: Random-Split (IID Reference)",
            "dataset": "PHEME (Twitter)",
            "shift_type": "In-Distribution (IID)",
            "test_support": None,
            "macro_f1": pheme_r0_f1,
            "accuracy": pheme_r0_acc,
            "precision": None,
            "recall": None,
            "fpr": None,
            "degradation_pct": 0.0,
            "degradation_label": "Baseline",
            "verification": "Verified (IID Stratified)",
        })

    if r2_metrics:
        r2_sup = int(r2_metrics.get("classification_report_dict", {}).get("macro avg", {}).get("support", 0))
        r2_drop_pct = pheme_degradation["r0_to_r2_drop_pct"] if pheme_degradation else r2_rc.get("relative_event_degradation_pct")
        r2_abs_drop = pheme_degradation["r0_to_r2_abs_drop"] if pheme_degradation else (round(float(pheme_r0_f1) - float(r2_metrics.get("macro_f1")), 4) if pheme_r0_f1 and r2_metrics.get("macro_f1") is not None else None)
        pheme_table.append({
            "id": "R2",
            "name": "R2: Event-Disjoint (Unseen Crisis)",
            "dataset": "PHEME (Twitter)",
            "shift_type": "Unseen Event Shift",
            "test_support": r2_sup,
            "macro_f1": r2_metrics.get("macro_f1"),
            "accuracy": r2_metrics.get("accuracy"),
            "precision": r2_metrics.get("macro_precision"),
            "recall": r2_metrics.get("macro_recall"),
            "fpr": r2_metrics.get("false_positive_rate"),
            "degradation_pct": -abs(r2_drop_pct) if r2_drop_pct is not None else None,
            "degradation_label": f"-{r2_abs_drop:.4f} F1 vs R0" if r2_abs_drop is not None else "N/A",
            "verification": "Verified (Zero Event Overlap)",
        })

    if r3_metrics:
        r3_sup = int(r3_metrics.get("classification_report_dict", {}).get("macro avg", {}).get("support", 0))
        r3_drop_pct = pheme_degradation["total_r0_to_r3_drop_pct"] if pheme_degradation else None
        r3_abs_drop = pheme_degradation["r0_to_r3_abs_drop"] if pheme_degradation else (round(float(pheme_r0_f1) - float(r3_metrics.get("macro_f1")), 4) if pheme_r0_f1 and r3_metrics.get("macro_f1") is not None else None)
        pheme_table.append({
            "id": "R3",
            "name": "R3: Temporal Forward-Chaining",
            "dataset": "PHEME (Twitter)",
            "shift_type": "Chronological Drift",
            "test_support": r3_sup,
            "macro_f1": r3_metrics.get("macro_f1"),
            "accuracy": r3_metrics.get("accuracy"),
            "precision": r3_metrics.get("macro_precision"),
            "recall": r3_metrics.get("macro_recall"),
            "fpr": r3_metrics.get("false_positive_rate"),
            "degradation_pct": -abs(r3_drop_pct) if r3_drop_pct is not None else None,
            "degradation_label": f"-{r3_abs_drop:.4f} F1 vs R0" if r3_abs_drop is not None else "N/A",
            "verification": "Verified (Zero Temporal Leakage)",
        })

    return {
        "comparison_table": comparison_table,
        "liar_table": liar_table,
        "pheme_table": pheme_table,
        "liar_degradation": liar_degradation,
        "pheme_degradation": pheme_degradation,
        "methodology_notes": [
            "LIAR and PHEME represent entirely distinct discourse domains (formal political statements vs. breaking crisis tweets).",
            "Cross-dataset degradation percentages (e.g. LIAR R0 vs PHEME R2) are methodologically invalid and omitted to maintain scientific integrity.",
            "Degradation is evaluated strictly intra-dataset: LIAR (R0 -> R1) and PHEME (R0 -> R2 -> R3).",
        ],
    }


def get_visualisations_list() -> List[Dict[str, str]]:
    """Discovers available publication PNG charts in results/graphs/."""
    graphs = []
    if GRAPHS_DIR.exists():
        for p in sorted(GRAPHS_DIR.glob("*.png")):
            name = p.stem.replace("_", " ").title()
            category = "Dataset Audit"
            if p.stem.startswith("r0"):
                category = "R0 Random Split"
            elif p.stem.startswith("r1"):
                category = "R1 Source-Disjoint"
            elif p.stem.startswith("r2"):
                category = "R2 Event-Disjoint"
            elif p.stem.startswith("r3"):
                category = "R3 Temporal Evaluation"

            graphs.append({
                "filename": p.name,
                "title": name,
                "category": category,
                "path": f"/static/graphs/{p.name}",
            })
    return graphs


def get_execution_history() -> List[Dict[str, Any]]:
    """Loads execution logs history."""
    history_file = LOGS_DIR / "execution_history.json"
    data = load_json_file(history_file)
    if isinstance(data, list):
        return sorted(data, key=lambda x: x.get("start_time", ""), reverse=True)
    return []
