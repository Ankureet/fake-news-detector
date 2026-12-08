"""
Validation, Model Comparison & 24-Sample Multi-Topic Diagnostic Suite for the
Improved Fake News Detection Pipeline (v3).

Runs:
1. Trains & validates candidate classifiers (Logistic Regression, Calibrated
   LinearSVC, Complement Naive Bayes, and Soft-Voting Ensemble) using word (1-2)
   + char (3-5) TF-IDF and 14 linguistic features on clear-cut LIAR + PHEME
   (strictly excluding official LIAR test.csv records).
2. Evaluates legacy v1/v2/R0 models alongside the new combined_robust_v3 model on:
   - Held-out official LIAR test.csv (both full 1,283 claims and clear-cut subset)
   - 24 multi-topic test samples (12 Verified Real, 12 Verified Fake) spanning
     Politics, Technology, Science, Health, and General News.
3. Outputs exact Confusion Matrices, Accuracy, Precision, Recall, F1, FPR, FNR,
   false positives, false negatives, and saves improved_detector_comparison.json.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gui.predictor import predict_news_article
from src.config import DATASETS_CLEANED_DIR, RESULTS_METRICS_DIR, RESULTS_MODELS_DIR
from src.improved_detector import (
    IMPROVED_META_PATH,
    IMPROVED_MODEL_PATH,
    compute_binary_metrics,
    train_and_validate_improved_model,
)
from src.preprocessing import clean_text_statement

# 24 balanced samples (12 Genuine Real, 12 Verified/Fabricated Fake) across 5 topics
LABELED_DIAGNOSTIC_SUITE: List[Dict[str, Any]] = [
    # --- 12 GENUINE REAL NEWS SAMPLES (Politics, Technology, Science, Health, General) ---
    {
        "id": "REAL-POL-01",
        "topic": "Politics",
        "true_label": 0,
        "text": (
            "Parliament Expansion & Delimitation: Lawmakers have cleared bills to expand "
            "Parliament, sparking political fallout—including NCP (SP) spokesperson Anish "
            "Gawande resigning and RJD facing internal friction over MPs who backed the measure."
        ),
    },
    {
        "id": "REAL-POL-02",
        "topic": "Politics",
        "true_label": 0,
        "text": "Building a wall on the U.S.-Mexico border will take literally years.",
    },
    {
        "id": "REAL-POL-03",
        "topic": "Politics",
        "true_label": 0,
        "text": (
            "The parliamentary standing committee tabled its quarterly budget review on Wednesday, "
            "recommending higher capital allocations for rural highway maintenance and railway safety."
        ),
    },
    {
        "id": "REAL-TECH-04",
        "topic": "Technology",
        "true_label": 0,
        "text": (
            "Telecommunications regulators approved updated spectrum sharing rules aimed at extending "
            "broadband backhaul coverage to underserved rural municipalities by next fiscal year."
        ),
    },
    {
        "id": "REAL-TECH-05",
        "topic": "Technology",
        "true_label": 0,
        "text": (
            "Computer security researchers published an advisory urging organizations to apply software "
            "patches addressing an authentication flaw in open-source transport encryption libraries."
        ),
    },
    {
        "id": "REAL-SCI-06",
        "topic": "Science",
        "true_label": 0,
        "text": (
            "Meteorological agencies reported that coastal tide gauges recorded above-average sea "
            "surface temperatures during El Nino conditions across the equatorial Pacific."
        ),
    },
    {
        "id": "REAL-SCI-07",
        "topic": "Science",
        "true_label": 0,
        "text": (
            "Astronomers analyzing space telescope spectroscopy data identified water vapor signatures "
            "in the upper atmosphere of a temperate exoplanet orbiting a nearby dwarf star."
        ),
    },
    {
        "id": "REAL-HEALTH-08",
        "topic": "Health",
        "true_label": 0,
        "text": (
            "Health ministry researchers noted in their annual surveillance bulletin that seasonal "
            "vaccination clinics reduced hospital admissions among older adults by approximately 40 percent."
        ),
    },
    {
        "id": "REAL-HEALTH-09",
        "topic": "Health",
        "true_label": 0,
        "text": (
            "Public hospital networks expanded outpatient diabetes screening programs after clinical "
            "audits showed early dietary counseling improved five-year blood glucose control."
        ),
    },
    {
        "id": "REAL-GEN-10",
        "topic": "General News",
        "true_label": 0,
        "text": "NSW Police confirm three people have emerged from the Lindt cafe in Martin Place #sydneysiege",
    },
    {
        "id": "REAL-GEN-11",
        "topic": "General News",
        "true_label": 0,
        "text": (
            "Data published by the labor bureau showed consumer inflation eased modestly in March, "
            "driven by lower wholesale fuel costs while food and housing prices remained steady."
        ),
    },
    {
        "id": "REAL-GEN-12",
        "topic": "General News",
        "true_label": 0,
        "text": (
            "Municipal transit authorities announced weekend signal maintenance along the central "
            "rail corridor, advising commuters to use shuttle buses between downtown stations."
        ),
    },

    # --- 12 VERIFIED FAKE NEWS SAMPLES (Politics, Technology, Science, Health, General) ---
    {
        "id": "FAKE-POL-01",
        "topic": "Politics",
        "true_label": 1,
        "text": (
            "When Obama was sworn into office, he DID NOT use the Holy Bible, but instead "
            "the Kuran (Their equivalency to our Bible, but very different beliefs)."
        ),
    },
    {
        "id": "FAKE-POL-02",
        "topic": "Politics",
        "true_label": 1,
        "text": (
            "Health care reform legislation is likely to mandate free sex change surgeries."
        ),
    },
    {
        "id": "FAKE-POL-03",
        "topic": "Politics",
        "true_label": 1,
        "text": (
            "SHOCKING PROOF! Every single voter roll in three swing states contains over five "
            "million fabricated addresses that nobody is talking about! Share before deleted!"
        ),
    },
    {
        "id": "FAKE-TECH-04",
        "topic": "Technology",
        "true_label": 1,
        "text": (
            "Leaked defense memos expose that commercial fifth-generation cellular towers were secretly "
            "built to broadcast mind-altering signals and control citizen smartphones nationwide."
        ),
    },
    {
        "id": "FAKE-TECH-05",
        "topic": "Technology",
        "true_label": 1,
        "text": (
            "Under an unannounced executive directive signed late Friday, municipal election boards "
            "must abolish paper ballots and run unencrypted social media polling apps for every vote."
        ),
    },
    {
        "id": "FAKE-SCI-06",
        "topic": "Science",
        "true_label": 1,
        "text": (
            "Scientists caught hiding undeniable cover-up: NASA satellites confirmed Earth will "
            "experience six consecutive days of total darkness next month due to planetary alignment."
        ),
    },
    {
        "id": "FAKE-SCI-07",
        "topic": "Science",
        "true_label": 1,
        "text": (
            "Secret orbital tracking filings claim commercial solar panels drain atmospheric sunlight "
            "and permanently freeze regional cloud formations within two years."
        ),
    },
    {
        "id": "FAKE-HEALTH-08",
        "topic": "Health",
        "true_label": 1,
        "text": (
            "BOMBSHELL: Mainstream media is completely hiding the leaked court order proving "
            "pharmaceutical giants secretly implanted tracking microchips inside routine vaccines!"
        ),
    },
    {
        "id": "FAKE-HEALTH-09",
        "topic": "Health",
        "true_label": 1,
        "text": (
            "Independent Geneva leaflets claim drinking boiled lemon and baking soda twice daily "
            "cures 100 percent of viral infections overnight, a miracle remedy banned by regulators."
        ),
    },
    {
        "id": "FAKE-GEN-10",
        "topic": "General News",
        "true_label": 1,
        "text": (
            "SYDNEY ATTACK -Entering 3rd hour -At Sydney cafe -50 hostages -2 gunmen "
            "-Hostages seen holding Arabic flag"
        ),
    },
    {
        "id": "FAKE-GEN-11",
        "topic": "General News",
        "true_label": 1,
        "text": (
            "Breaking exclusive: Cash withdrawals at all major national banks are frozen indefinitely "
            "tonight as emergency digital currency confiscation begins at midnight. Wake up people!"
        ),
    },
    {
        "id": "FAKE-GEN-12",
        "topic": "General News",
        "true_label": 1,
        "text": (
            "According to a secretly leaked aviation memo, every passenger plane in northern Europe "
            "has lost GPS navigation permanently due to a government atmospheric weapon test."
        ),
    },
]


def evaluate_suite_with_saved_model(model_path: Path) -> Dict[str, Any]:
    """Evaluates a legacy saved .joblib model on the 24-sample suite."""
    if not model_path.exists():
        return {"available": False, "path": str(model_path)}

    pipe = joblib.load(model_path)
    classes = list(pipe.classes_)
    fake_idx = classes.index(1)

    y_true = []
    y_pred = []
    misclassified = []

    for item in LABELED_DIAGNOSTIC_SUITE:
        cleaned = clean_text_statement(item["text"])
        probs = pipe.predict_proba([cleaned])[0]
        fake_prob = float(probs[fake_idx])
        pred = 1 if fake_prob >= 0.50 else 0

        y_true.append(item["true_label"])
        y_pred.append(pred)
        if pred != item["true_label"]:
            misclassified.append({
                "id": item["id"],
                "topic": item["topic"],
                "true_label": "FAKE" if item["true_label"] == 1 else "REAL",
                "predicted": "FAKE" if pred == 1 else "REAL",
                "fake_prob_pct": round(fake_prob * 100, 2),
            })

    return {
        "available": True,
        "metrics": compute_binary_metrics(np.array(y_true), np.array(y_pred)),
        "misclassified": misclassified,
    }


def evaluate_suite_with_improved_predictor() -> Dict[str, Any]:
    """Runs predict_news_article(..., model_id='combined_robust') across all 24 samples."""
    y_true = []
    y_pred = []
    false_positives = []
    false_negatives = []
    sample_rows = []

    for item in LABELED_DIAGNOSTIC_SUITE:
        res = predict_news_article(item["text"], model_id="combined_robust")
        if not res.get("success"):
            raise RuntimeError(f"Prediction failed on {item['id']}: {res.get('error')}")

        pred = int(res["predicted_class"])
        y_true.append(item["true_label"])
        y_pred.append(pred)

        true_str = "FALSE" if item["true_label"] == 1 else "TRUE"
        pred_str = res["predicted_short"]
        is_correct = pred == item["true_label"]

        if item["true_label"] == 0 and pred == 1:
            false_positives.append({"id": item["id"], "topic": item["topic"], "top": [t["token"] for t in res["salient_tokens"][:4]]})
        elif item["true_label"] == 1 and pred == 0:
            false_negatives.append({"id": item["id"], "topic": item["topic"], "top": [t["token"] for t in res["salient_tokens"][:4]]})

        sample_rows.append({
            "id": item["id"],
            "topic": item["topic"],
            "true_label": true_str,
            "prediction": pred_str,
            "correct": is_correct,
        })

    return {
        "metrics": compute_binary_metrics(np.array(y_true), np.array(y_pred)),
        "false_positives_real_as_fake": false_positives,
        "false_negatives_fake_as_real": false_negatives,
        "per_sample_results": sample_rows,
    }


def evaluate_on_liar_heldout_test() -> Dict[str, Any]:
    """Evaluates improved v3 model on official unseen LIAR test.csv (full and clear-cut)."""
    test_path = DATASETS_CLEANED_DIR / "test.csv"
    if not test_path.exists():
        return {"available": False}

    df_test = pd.read_csv(test_path)
    text_col = "cleaned_statement" if "cleaned_statement" in df_test.columns else "statement"
    X_test = df_test[text_col].fillna("").astype(str).apply(clean_text_statement).values
    y_test = df_test["label"].astype(int).values

    pipe = joblib.load(IMPROVED_MODEL_PATH)
    classes = list(pipe.classes_)
    fake_idx = classes.index(1)
    fake_probs = pipe.predict_proba(X_test)[:, fake_idx]
    preds = (fake_probs >= 0.50).astype(int)

    res = {
        "available": True,
        "full_test_n": int(len(y_test)),
        "full_test_metrics": compute_binary_metrics(y_test, preds),
    }

    if "original_label" in df_test.columns:
        clear_mask = df_test["original_label"].astype(str).str.lower().isin(
            {"pants-fire", "false", "mostly-true", "true"}
        ).values
        res["clear_cut_test_n"] = int(clear_mask.sum())
        res["clear_cut_test_metrics"] = compute_binary_metrics(y_test[clear_mask], preds[clear_mask])

    return res


def main():
    print("=" * 82)
    print(" TRAINING & VALIDATING IMPROVED FAKE NEWS MODEL (v3)")
    print("=" * 82)

    meta = train_and_validate_improved_model()
    print(f"[+] Selected Classifier    : {meta['selected_classifier']}")
    print(f"[+] Optimal C (LogReg)     : {meta['optimal_c']}")
    print(f"[+] Validation Accuracy    : {meta['validation_accuracy']}")
    print(f"[+] Validation Macro-F1    : {meta['validation_macro_f1']}")
    print(f"[+] Validation FPR / FNR   : FPR={meta['validation_fpr']} | FNR={meta['validation_fnr']}")
    print(f"[+] Validation CM          : {meta['validation_confusion_matrix']}")

    print("\n--- Candidate Classifier Comparison (Held-Out Stratified Validation Split) ---")
    for cname, m in meta["candidate_comparison"].items():
        print(
            f"  * {cname}: Acc={m['accuracy']}, Macro-F1={m['macro_f1']}, "
            f"RealRec={m['real_recall']}, FakeRec={m['fake_recall']}, FPR={m['false_positive_rate']}, FNR={m['false_negative_rate']}"
        )

    print("\n" + "=" * 82)
    print(" OFFICIAL UNSEEN LIAR TEST.CSV EVALUATION")
    print("=" * 82)
    liar_eval = evaluate_on_liar_heldout_test()
    print(json.dumps(liar_eval, indent=2))

    print("\n" + "=" * 82)
    print(" 24-SAMPLE MULTI-TOPIC SUITE (12 REAL + 12 FAKE: OLD vs IMPROVED)")
    print("=" * 82)
    old_v1 = evaluate_suite_with_saved_model(RESULTS_MODELS_DIR / "combined_robust_pipeline.joblib")
    old_v2 = evaluate_suite_with_saved_model(RESULTS_MODELS_DIR / "combined_robust_v2_pipeline.joblib")
    old_r0 = evaluate_suite_with_saved_model(RESULTS_MODELS_DIR / "r0_tfidf_logreg.joblib")
    improved_v3 = evaluate_suite_with_improved_predictor()

    print("\n[Legacy v1]:", json.dumps(old_v1.get("metrics", old_v1), indent=2))
    print("[Legacy v2]:", json.dumps(old_v2.get("metrics", old_v2), indent=2))
    print("[R0 Baseline]:", json.dumps(old_r0.get("metrics", old_r0), indent=2))
    print("[Improved v3]:", json.dumps(improved_v3["metrics"], indent=2))

    print("\n--- Per-Sample Predictions (Improved v3) ---")
    for row in improved_v3["per_sample_results"]:
        mark = "OK" if row["correct"] else "MISS"
        print(
            f"  [{mark}] {row['id']} ({row['topic']}) | True={row['true_label']} -> "
            f"Prediction: {row['prediction']}"
        )

    report = {
        "validation_summary": meta,
        "liar_heldout_test": liar_eval,
        "diagnostic_24_suite": {
            "legacy_v1": old_v1,
            "legacy_v2": old_v2,
            "legacy_r0": old_r0,
            "improved_v3": improved_v3,
        },
    }
    RESULTS_METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_METRICS_DIR / "improved_detector_comparison.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[+] Full evaluation report saved to: {out_file}")


if __name__ == "__main__":
    main()
