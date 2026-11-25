"""
Model Inference and Article Prediction Engine.
Evaluates submitted news articles using the framework's actual saved pipelines:
- R0: Random-Split Baseline (LIAR)
- R1: Source-Disjoint Model (LIAR)
- R2: Event-Disjoint Model (PHEME)
- R3: Temporal Forward-Chaining Model (PHEME)

Applies exact training preprocessing (clean_text_statement) and matches the
pipeline's fitted TF-IDF vectorizer and Logistic Regression classifier.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "results" / "models"

from src.preprocessing import clean_text_statement

AVAILABLE_MODELS: Dict[str, Dict[str, Any]] = {
    "r2": {
        "id": "r2",
        "name": "R2: Event-Disjoint Model (Recommended)",
        "short_name": "R2 Event-Disjoint",
        "dataset": "PHEME Crisis Rumours (Twitter)",
        "domain": "Breaking Crisis Events",
        "shift_type": "Event Shift (Unseen Crises)",
        "protocol": "Event-Disjoint Partition across 9 breaking events (0 event overlap)",
        "filename": "r2_tfidf_logreg.joblib",
        "optimal_c": 10.0,
        "validation_f1": 0.3937,
        "test_f1": 0.5051,
        "description": "Trained on breaking crisis rumour threads to evaluate whether deceptive patterns generalize across unseen breaking events.",
    },
    "r3": {
        "id": "r3",
        "name": "R3: Temporal Forward-Chaining Model",
        "short_name": "R3 Temporal Forward",
        "dataset": "PHEME Crisis Rumours (Twitter)",
        "domain": "Chronological Social Streams",
        "shift_type": "Temporal Drift (Future Events)",
        "protocol": "Chronological Forward Partition (Aug-Dec 2014 Train -> Jan-Mar 2015 Test)",
        "filename": "r3_tfidf_logreg.joblib",
        "optimal_c": 100.0,
        "validation_f1": 0.3801,
        "test_f1": 0.4219,
        "description": "Trained exclusively on past historical rumours to evaluate temporal vocabulary degradation on future breaking news.",
    },
    "r0": {
        "id": "r0",
        "name": "R0: Random-Split Baseline Model",
        "short_name": "R0 Random Baseline",
        "dataset": "LIAR Benchmark (PolitiFact)",
        "domain": "Political Statements & Claims",
        "shift_type": "In-Distribution (IID Baseline)",
        "protocol": "70/10/20 Stratified Random Split with duplicate clustering",
        "filename": "r0_tfidf_logreg.joblib",
        "optimal_c": 0.01,
        "validation_f1": 0.6055,
        "test_f1": 0.6167,
        "description": "Standard in-distribution baseline trained on political claims and PolitiFact fact-checking statements.",
    },
    "r1": {
        "id": "r1",
        "name": "R1: Source-Disjoint Model",
        "short_name": "R1 Source-Disjoint",
        "dataset": "LIAR Benchmark (PolitiFact)",
        "domain": "Political Statements & Claims",
        "shift_type": "Speaker/Source Shift",
        "protocol": "Speaker-Disjoint GroupKFold Split (Zero speaker overlap)",
        "filename": "r1_tfidf_logreg.joblib",
        "optimal_c": 1.0,
        "validation_f1": 0.5790,
        "test_f1": 0.6124,
        "description": "Trained on political statements partitioned by speaker to test generalisation across completely unseen public figures.",
    },
}

# Cache for loaded models in memory
_LOADED_MODELS: Dict[str, Any] = {}


def get_available_models_info() -> List[Dict[str, Any]]:
    """Returns detailed information and file availability for each trained model."""
    info_list = []
    for model_id, meta in AVAILABLE_MODELS.items():
        model_path = MODELS_DIR / meta["filename"]
        exists = model_path.exists()
        file_size = model_path.stat().st_size if exists else 0
        info_list.append({
            **meta,
            "exists": exists,
            "file_size_kb": round(file_size / 1024, 1),
            "file_path": str(model_path),
        })
    return info_list


def load_model_pipeline(model_id: str):
    """
    Loads and caches a saved scikit-learn Pipeline from results/models/.
    Validates that the pipeline contains both the TF-IDF vectorizer and the classifier.
    """
    model_id = model_id.lower().strip()
    if model_id not in AVAILABLE_MODELS:
        raise ValueError(
            f"Unknown model ID '{model_id}'. Available models: {list(AVAILABLE_MODELS.keys())}"
        )

    if model_id in _LOADED_MODELS:
        return _LOADED_MODELS[model_id]

    meta = AVAILABLE_MODELS[model_id]
    model_path = MODELS_DIR / meta["filename"]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. "
            f"Please ensure {meta['filename']} exists in 'results/models/'."
        )

    try:
        pipeline = joblib.load(model_path)
    except Exception as e:
        raise RuntimeError(f"Failed to load model file '{model_path.name}': {str(e)}")

    # Verify pipeline architecture
    if not hasattr(pipeline, "named_steps"):
        raise ValueError(f"Loaded object from {model_path.name} is not a valid scikit-learn Pipeline.")

    steps = pipeline.named_steps
    if "tfidf" not in steps:
        raise ValueError(f"Pipeline {model_path.name} is missing the matching 'tfidf' vectorizer step.")
    if "clf" not in steps:
        raise ValueError(f"Pipeline {model_path.name} is missing the 'clf' classifier step.")

    _LOADED_MODELS[model_id] = pipeline
    return pipeline


def predict_news_article(
    raw_text: str,
    model_id: str = "r2",
) -> Dict[str, Any]:
    """
    Performs model-based veracity prediction for a submitted news article or statement.

    Workflow:
    1. Validates non-empty input text.
    2. Applies canonical training preprocessing (NFKC, [URL], [USER], whitespace normalization).
    3. Transforms text via the pipeline's fitted TF-IDF vectorizer.
    4. Computes class prediction (0=Real, 1=Fake) and class probabilities via Logistic Regression.
    5. Returns structured analysis with model metadata and scientific disclaimer.
    """
    if not raw_text or not str(raw_text).strip():
        return {
            "success": False,
            "error": "The submitted article text is empty. Please enter news text or upload a .txt file.",
        }

    raw_text = str(raw_text).strip()
    if len(raw_text) < 10:
        return {
            "success": False,
            "error": "Article text is too short to analyze reliably (minimum 10 characters required).",
        }

    # 1. Clean Text with exact training preprocessor
    cleaned_text = clean_text_statement(raw_text)
    if not cleaned_text:
        return {
            "success": False,
            "error": "No meaningful lexical content remained after text cleaning.",
        }

    # 2. Load Model Pipeline
    model_id = model_id.lower().strip()
    try:
        pipeline = load_model_pipeline(model_id)
        meta = AVAILABLE_MODELS[model_id]
    except Exception as e:
        return {
            "success": False,
            "error": f"Model loading error: {str(e)}",
        }

    # 3. Model Inference
    try:
        pred_class = int(pipeline.predict([cleaned_text])[0])
        has_proba = hasattr(pipeline, "predict_proba")

        if has_proba:
            probs = pipeline.predict_proba([cleaned_text])[0]
            classes = list(pipeline.classes_)
            real_idx = classes.index(0) if 0 in classes else 0
            fake_idx = classes.index(1) if 1 in classes else 1

            real_prob = float(probs[real_idx])
            fake_prob = float(probs[fake_idx])
            confidence_pct = round(float(probs[classes.index(pred_class)]) * 100, 2)
        else:
            real_prob = 1.0 if pred_class == 0 else 0.0
            fake_prob = 1.0 if pred_class == 1 else 0.0
            confidence_pct = 100.0

        predicted_label = "REAL NEWS" if pred_class == 0 else "FAKE NEWS"
        label_class_str = "label-real" if pred_class == 0 else "label-fake"

        # Extract top influential n-grams from TF-IDF transformation
        tfidf_step = pipeline.named_steps["tfidf"]
        clf_step = pipeline.named_steps["clf"]
        vec_features = tfidf_step.transform([cleaned_text])
        feature_names = tfidf_step.get_feature_names_out()

        # Non-zero feature indices in the submitted text
        nonzero_indices = vec_features.indices
        salient_tokens = []
        if len(nonzero_indices) > 0 and hasattr(clf_step, "coef_"):
            coefs = clf_step.coef_[0]  # Positive coef -> Fake (1), Negative coef -> Real (0)
            for idx in nonzero_indices:
                token = feature_names[idx]
                tfidf_val = vec_features[0, idx]
                weight = coefs[idx] * tfidf_val
                salient_tokens.append({
                    "token": token,
                    "weight": round(float(weight), 4),
                    "supports": "Fake (1)" if weight > 0 else "Real (0)",
                })
            # Sort by absolute weight magnitude
            salient_tokens = sorted(salient_tokens, key=lambda x: abs(x["weight"]), reverse=True)[:8]

        # Word & Char counts
        word_count = len(raw_text.split())
        char_count = len(raw_text)

        explanation = (
            f"The article was normalized using Unicode NFKC with entity placeholders ([URL], [USER]). "
            f"The fitted TF-IDF vectorizer extracted word unigrams and bigrams matching the model's vocabulary. "
            f"The Logistic Regression classifier evaluated the resulting feature vector against its learned decision "
            f"boundary (regularization C={meta['optimal_c']}), assigning a {confidence_pct}% probability to {predicted_label}."
        )

        return {
            "success": True,
            "predicted_label": predicted_label,
            "predicted_class": pred_class,
            "label_class_str": label_class_str,
            "confidence_pct": confidence_pct,
            "real_probability_pct": round(real_prob * 100, 2),
            "fake_probability_pct": round(fake_prob * 100, 2),
            "original_text": raw_text,
            "cleaned_text": cleaned_text,
            "word_count": word_count,
            "char_count": char_count,
            "model_id": model_id,
            "model_name": meta["name"],
            "model_dataset": meta["dataset"],
            "model_domain": meta["domain"],
            "shift_type": meta["shift_type"],
            "protocol": meta["protocol"],
            "optimal_c": meta["optimal_c"],
            "test_f1": meta["test_f1"],
            "salient_tokens": salient_tokens,
            "explanation": explanation,
            "disclaimer": (
                "This prediction is generated by an experimental machine-learning model. "
                "It does not independently verify the factual accuracy of the submitted news article."
            ),
        }

    except Exception as e:
        return {
            "success": False,
            "error": f"Prediction failed during model inference: {str(e)}",
        }
