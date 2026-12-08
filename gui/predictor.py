"""
Model Inference and Article Prediction Engine.
Evaluates submitted news articles using the framework's saved pipelines:
- Combined Robust Veracity Model v3 (Recommended default: Clear-Cut LIAR +
  PHEME with Word+Char TF-IDF + Linguistic Features & Calibrated Soft-Voting)
- R0: Random-Split Baseline (LIAR)
- R1: Source-Disjoint Model (LIAR)
- R2: Event-Disjoint Model (PHEME)
- R3: Temporal Forward-Chaining Model (PHEME)

Guarantees exact preprocessing parity (clean_text_statement), verified class
probability mapping (0 = Real, 1 = Fake), 100% consistent Real/Fake prediction vs.
complementary probabilities, and transparent feature attribution.
"""

import json
import re
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "results" / "models"
CLEANED_DIR = PROJECT_ROOT / "datasets" / "cleaned"
COMBINED_MODEL_PATH = MODELS_DIR / "combined_robust_v3_pipeline.joblib"
COMBINED_META_PATH = MODELS_DIR / "combined_robust_v3_meta.json"

from src.fact_verifier import combine_ml_and_fact_verification, verify_article_facts
from src.improved_detector import (
    _NEUTRAL_FILLER_TOKENS,
    _SENSATIONAL_PATTERN,
    LinguisticFeatureTransformer,
    count_meaningful_lexical_hits,
    train_and_validate_improved_model,
)
from src.preprocessing import clean_text_statement

AVAILABLE_MODELS: Dict[str, Dict[str, Any]] = {
    "combined_robust": {
        "id": "combined_robust",
        "name": "Combined Robust Veracity Model v3 (Recommended)",
        "short_name": "Combined Robust v3",
        "dataset": "LIAR (Clear-Cut Train+Valid) + PHEME (Verified)",
        "domain": "Political Claims, News & Crisis Rumours",
        "shift_type": "Calibrated Word+Char TF-IDF + Linguistic Features",
        "protocol": "Trained on clear-cut LIAR + PHEME with balanced domain weighting and calibrated 0.50 cutoff",
        "filename": "combined_robust_v3_pipeline.joblib",
        "optimal_c": 2.0,
        "decision_threshold": 0.50,
        "selected_classifier": "Pending local training",
        "validation_f1": 0.0,
        "test_f1": 0.0,
        "description": "Calibrated multi-domain classifier combining word (1-2) and char (3-5) TF-IDF n-grams with 14 linguistic features on clear-cut verified benchmarks.",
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
        "decision_threshold": 0.50,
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
        "protocol": "Speaker-Disjoint Split (Zero speaker overlap)",
        "filename": "r1_tfidf_logreg.joblib",
        "optimal_c": 1.0,
        "decision_threshold": 0.50,
        "validation_f1": 0.5790,
        "test_f1": 0.6124,
        "description": "Trained on political statements partitioned by speaker to test generalisation across unseen public figures.",
    },
    "r2": {
        "id": "r2",
        "name": "R2: Event-Disjoint Model (Shift Diagnostic)",
        "short_name": "R2 Event-Disjoint",
        "dataset": "PHEME Crisis Rumours (Twitter)",
        "domain": "Breaking Crisis Events",
        "shift_type": "Event Shift (Unseen Crises)",
        "protocol": "Event-Disjoint Partition across 9 breaking events (0 event overlap)",
        "filename": "r2_tfidf_logreg.joblib",
        "optimal_c": 10.0,
        "decision_threshold": 0.50,
        "validation_f1": 0.3937,
        "test_f1": 0.5051,
        "description": "Diagnostic OOD model showing how event shift degrades Fake recall (22.6%) on unseen crisis events.",
    },
    "r3": {
        "id": "r3",
        "name": "R3: Temporal Forward-Chaining Model (Shift Diagnostic)",
        "short_name": "R3 Temporal Forward",
        "dataset": "PHEME Crisis Rumours (Twitter)",
        "domain": "Chronological Social Streams",
        "shift_type": "Temporal Drift (Future Events)",
        "protocol": "Chronological Forward Partition (Aug-Dec 2014 Train -> Jan-Mar 2015 Test)",
        "filename": "r3_tfidf_logreg.joblib",
        "optimal_c": 100.0,
        "decision_threshold": 0.50,
        "validation_f1": 0.3801,
        "test_f1": 0.4219,
        "description": "Diagnostic OOD model showing chronological drift where Fake recall drops to 11.0% on future events.",
    },
}

_LOADED_MODELS: Dict[str, Any] = {}
_MODEL_LOCK = threading.Lock()


def _safe_console_print(msg: str) -> None:
    """Safely prints Unicode diagnostics on Windows cp1252 or UTF-8 terminals without raising."""
    try:
        print(msg)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(msg.encode(enc, errors="replace").decode(enc, errors="replace"))


def _load_combined_meta() -> None:
    """Syncs combined_robust metadata from disk."""
    if COMBINED_META_PATH.exists():
        try:
            with open(COMBINED_META_PATH, "r", encoding="utf-8") as f:
                meta = json.load(f)
            AVAILABLE_MODELS["combined_robust"]["optimal_c"] = meta.get("optimal_c", 2.0)
            AVAILABLE_MODELS["combined_robust"]["decision_threshold"] = meta.get("decision_threshold", 0.50)
            AVAILABLE_MODELS["combined_robust"]["selected_classifier"] = meta.get(
                "selected_classifier", "Calibrated Classifier"
            )
            AVAILABLE_MODELS["combined_robust"]["validation_f1"] = meta.get("validation_macro_f1", 0.0)
            AVAILABLE_MODELS["combined_robust"]["test_f1"] = meta.get("validation_macro_f1", 0.0)
        except Exception:
            pass


def _ensure_combined_robust_model() -> None:
    """Builds and caches combined_robust_v3 if not already present on disk."""
    if COMBINED_MODEL_PATH.exists() and COMBINED_META_PATH.exists():
        _load_combined_meta()
        return

    retrain_combined_model()


def retrain_combined_model() -> Dict[str, Any]:
    """Rebuilds combined_robust_v3 from cleaned + live datasets and clears model cache."""
    meta = train_and_validate_improved_model(
        cleaned_dir=CLEANED_DIR,
        model_path=COMBINED_MODEL_PATH,
        meta_path=COMBINED_META_PATH,
    )
    _LOADED_MODELS.pop("combined_robust", None)
    _load_combined_meta()
    return meta


def get_available_models_info() -> List[Dict[str, Any]]:
    """Returns detailed information and file availability for each trained model."""
    if COMBINED_META_PATH.exists():
        _load_combined_meta()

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
    Validates that the pipeline contains a vectorizer ('tfidf' or 'features') and 'clf'.
    """
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("Invalid model selection: 'model_id' must be a non-empty string.")

    model_id = model_id.lower().strip()
    if model_id not in AVAILABLE_MODELS:
        raise ValueError(
            f"Model loading failure: unknown model ID '{model_id}'. "
            f"Available models: {', '.join(AVAILABLE_MODELS.keys())}."
        )

    with _MODEL_LOCK:
        if model_id == "combined_robust":
            _ensure_combined_robust_model()

        if model_id in _LOADED_MODELS:
            return _LOADED_MODELS[model_id]

        meta = AVAILABLE_MODELS[model_id]
        model_path = MODELS_DIR / meta["filename"]

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model loading failure: serialized file '{meta['filename']}' is missing from '{MODELS_DIR}'."
            )

        try:
            pipeline = joblib.load(model_path)
        except Exception as e:
            raise RuntimeError(f"Model loading failure: failed to load '{model_path.name}' ({str(e)}).")

        if not hasattr(pipeline, "named_steps"):
            raise ValueError(f"Model loading failure: '{model_path.name}' is not a valid scikit-learn Pipeline.")

        steps = pipeline.named_steps
        if "tfidf" not in steps and "features" not in steps:
            raise ValueError(f"Model loading failure: '{model_path.name}' is missing the vectorizer step.")
        if "clf" not in steps:
            raise ValueError(f"Model loading failure: '{model_path.name}' is missing the classifier step.")

        _LOADED_MODELS[model_id] = pipeline
        return pipeline


def _extract_linear_coefs(clf_step) -> Optional[np.ndarray]:
    """
    Extracts signed linear weights (positive => Fake (1), negative => Real (0))
    from LogisticRegression, CalibratedClassifierCV, ComplementNB, or VotingClassifier
    using normalized weighted blending across all linear/probabilistic estimators.
    """
    if hasattr(clf_step, "coef_"):
        return np.asarray(clf_step.coef_[0], dtype=float)
    if hasattr(clf_step, "feature_log_prob_"):
        # ComplementNB predicts using -feature_log_prob_, so class-1 minus class-0 log-odds is [0] - [1]
        flp = np.asarray(clf_step.feature_log_prob_, dtype=float)
        if flp.ndim == 2 and flp.shape[0] >= 2:
            classes = list(getattr(clf_step, "classes_", [0, 1]))
            idx0 = classes.index(0) if 0 in classes else 0
            idx1 = classes.index(1) if 1 in classes else 1
            return flp[idx0] - flp[idx1]
    if hasattr(clf_step, "calibrated_classifiers_"):
        coefs = []
        for cal in clf_step.calibrated_classifiers_:
            est = getattr(cal, "estimator", None) or getattr(cal, "base_estimator", None)
            if est is not None and hasattr(est, "coef_"):
                coefs.append(np.asarray(est.coef_[0], dtype=float))
        if coefs:
            return np.mean(coefs, axis=0)
    if hasattr(clf_step, "named_estimators_"):
        weights = getattr(clf_step, "weights", None)
        est_items = list(clf_step.named_estimators_.items())
        blended: Optional[np.ndarray] = None
        total_w = 0.0
        for idx, (_name, est) in enumerate(est_items):
            sub = _extract_linear_coefs(est)
            if sub is None:
                continue
            w = float(weights[idx]) if weights is not None and idx < len(weights) else 1.0
            norm = float(np.linalg.norm(sub))
            scaled = (sub / norm) if norm > 1e-12 else sub
            if blended is None:
                blended = w * scaled
                total_w += w
            elif sub.shape == blended.shape:
                blended = blended + (w * scaled)
                total_w += w
        if blended is not None and total_w > 0.0:
            # Preserve LR-compatible magnitude while blending direction across LR+SVC+NB
            lr_est = clf_step.named_estimators_.get("lr")
            lr_norm = float(np.linalg.norm(lr_est.coef_[0])) if lr_est is not None and hasattr(lr_est, "coef_") else 1.0
            return (blended / total_w) * max(1.0, lr_norm)
    return None


def _get_transformer_feature_names(t_name: str, t_obj) -> np.ndarray:
    """Safely resolves output feature names for a TF-IDF or linguistic step."""
    try:
        return t_obj.get_feature_names_out()
    except Exception:
        if t_name == "ling_pipe":
            return np.array(LinguisticFeatureTransformer.FEATURE_NAMES, dtype=object)
        raise


def _extract_salient_features(
    pipeline,
    cleaned_text: str,
    full_fake_prob: float,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """
    Extracts top-8 influential features (word n-grams and linguistic cues) plus
    total matched n-grams and non-trivial lexical hits.
    """
    steps = pipeline.named_steps
    clf_step = steps["clf"]
    coefs = _extract_linear_coefs(clf_step)
    salient_tokens: List[Dict[str, Any]] = []

    if "tfidf" in steps:
        word_vec = steps["tfidf"]
        vec_features = word_vec.transform([cleaned_text])
        feature_names = word_vec.get_feature_names_out()
        matched_vocab_count = int(vec_features.nnz)
        meaningful_hits = count_meaningful_lexical_hits(cleaned_text, word_vec)

        if matched_vocab_count > 0 and coefs is not None:
            for idx in vec_features.indices:
                token = str(feature_names[idx])
                tok_parts = token.lower().split()
                if all(p in _NEUTRAL_FILLER_TOKENS for p in tok_parts):
                    continue
                weight = float(coefs[idx] * vec_features[0, idx])
                salient_tokens.append({
                    "token": token,
                    "weight": round(weight, 4),
                    "supports": "FAKE" if weight > 0 else "REAL",
                })
    else:
        union = steps["features"]
        transformers = dict(union.transformer_list)
        weights_map = getattr(union, "transformer_weights", None) or {}
        word_vec = transformers["word_tfidf"]

        word_mat = word_vec.transform([cleaned_text])
        matched_vocab_count = int(word_mat.nnz)
        meaningful_hits = count_meaningful_lexical_hits(cleaned_text, word_vec)

        if coefs is not None:
            offset = 0
            for t_name, t_obj in union.transformer_list:
                t_weight = float(weights_map.get(t_name, 1.0))
                t_mat = t_obj.transform([cleaned_text])
                n_cols = t_mat.shape[1]
                t_coefs = coefs[offset : offset + n_cols]
                offset += n_cols

                if t_name == "char_tfidf":
                    continue

                f_names = _get_transformer_feature_names(t_name, t_obj)
                if hasattr(t_mat, "indices"):
                    indices = t_mat.indices
                    vals = [t_mat[0, idx] for idx in indices]
                else:
                    row = np.asarray(t_mat[0]).ravel()
                    indices = np.nonzero(row)[0]
                    vals = [row[idx] for idx in indices]

                for idx, val in zip(indices, vals):
                    token = str(f_names[idx])
                    if t_name == "word_tfidf":
                        tok_parts = token.lower().split()
                        if all(p in _NEUTRAL_FILLER_TOKENS for p in tok_parts):
                            continue
                    w = float(t_coefs[idx] * val * t_weight)
                    if abs(w) < 1e-4:
                        continue
                    display_tok = token.replace("ling:", "[STYLE] ")
                    salient_tokens.append({
                        "token": display_tok,
                        "weight": round(w, 4),
                        "supports": "FAKE" if w > 0 else "REAL",
                    })
        elif matched_vocab_count > 0 and hasattr(pipeline, "predict_proba"):
            # Exact leave-one-token-out sensitivity fallback for non-linear models
            feature_names = word_vec.get_feature_names_out()
            classes = list(pipeline.classes_)
            fake_idx = classes.index(1) if 1 in classes else 1
            seen = set()
            for idx in word_mat.indices[:25]:
                tok = str(feature_names[idx])
                if tok in seen or all(p in _NEUTRAL_FILLER_TOKENS for p in tok.lower().split()):
                    continue
                seen.add(tok)
                masked = re.sub(rf"\b{re.escape(tok)}\b", " ", cleaned_text, flags=re.IGNORECASE)
                masked_prob = float(pipeline.predict_proba([masked])[0][fake_idx])
                delta = full_fake_prob - masked_prob
                if abs(delta) >= 1e-4:
                    salient_tokens.append({
                        "token": tok,
                        "weight": round(delta, 4),
                        "supports": "FAKE" if delta > 0 else "REAL",
                    })

    salient_tokens = sorted(salient_tokens, key=lambda x: abs(x["weight"]), reverse=True)[:8]
    return salient_tokens, matched_vocab_count, meaningful_hits


def predict_news_article(
    raw_text: str,
    model_id: str = "combined_robust",
) -> Dict[str, Any]:
    """
    Performs model-based veracity prediction for a submitted news article or statement.
    Ensures exact class-index mapping (0=Real, 1=Fake), consistent binary prediction
    matching whichever probability exceeds 50%, and complementary confidences summing to 100%.
    """
    if raw_text is None:
        return {
            "success": False,
            "error": "Missing input: no article text was provided. Please enter text or upload a .txt file.",
        }

    if not isinstance(raw_text, str):
        return {
            "success": False,
            "error": "Invalid input: article text must be provided as plain text.",
        }

    raw_text = raw_text.strip()
    if not raw_text:
        return {
            "success": False,
            "error": "Empty article submission: please enter news text or upload a .txt file before analysing.",
        }

    if len(raw_text) < 10:
        return {
            "success": False,
            "error": (
                f"Very short input ({len(raw_text)} characters): please enter at least 10 characters "
                "and 3 meaningful words for reliable analysis."
            ),
        }

    cleaned_text = clean_text_statement(raw_text)
    cleaned_no_placeholders = re.sub(r"\[URL\]|\[USER\]", " ", cleaned_text)
    alpha_words = re.findall(r"[A-Za-z]{2,}", cleaned_no_placeholders)
    if not cleaned_text or len(alpha_words) < 3:
        return {
            "success": False,
            "error": (
                "Missing or invalid content: please provide at least 3 meaningful words "
                "(input cannot consist solely of URLs, @mentions, numbers, or punctuation)."
            ),
        }

    if not isinstance(model_id, str) or not model_id.strip():
        return {
            "success": False,
            "error": "Model loading failure: no valid evaluation model was specified.",
        }

    model_id = model_id.lower().strip()
    try:
        pipeline = load_model_pipeline(model_id)
        meta = AVAILABLE_MODELS[model_id]
    except Exception as e:
        return {
            "success": False,
            "error": str(e) if "Model loading" in str(e) else f"Model loading failure: {str(e)}",
        }

    try:
        if hasattr(pipeline, "predict_proba"):
            probs = pipeline.predict_proba([cleaned_text])[0]
            classes = list(pipeline.classes_)
            if 0 not in classes or 1 not in classes:
                raise ValueError(f"Unexpected model class labels: {classes}")
            real_idx = classes.index(0)
            fake_idx = classes.index(1)

            real_prob = float(probs[real_idx])
            fake_prob = float(probs[fake_idx])
            total_prob = real_prob + fake_prob
            if total_prob > 0:
                real_prob /= total_prob
                fake_prob /= total_prob
        else:
            raw_cls = int(pipeline.predict([cleaned_text])[0])
            real_prob = 1.0 if raw_cls == 0 else 0.0
            fake_prob = 1.0 if raw_cls == 1 else 0.0

        # Prediction is strictly derived from complementary calibrated probabilities
        # Class 0 = genuine/real -> REAL; Class 1 = fake/false -> FAKE
        pred_class = 1 if fake_prob >= 0.50 else 0
        predicted_label = "FAKE" if pred_class == 1 else "REAL"
        label_class_str = "label-fake" if pred_class == 1 else "label-real"

        real_prob_pct = round(real_prob * 100.0, 2)
        fake_prob_pct = round(100.0 - real_prob_pct, 2)
        confidence_pct = fake_prob_pct if pred_class == 1 else real_prob_pct

        salient_tokens, matched_vocab_count, meaningful_hits = _extract_salient_features(
            pipeline, cleaned_text, full_fake_prob=fake_prob
        )

        is_uncertain = meaningful_hits < 3
        uncertainty_note = None
        if is_uncertain:
            uncertainty_note = (
                f"Limited in-domain vocabulary overlap ({meaningful_hits} content n-grams matched). "
                "Verify against external news sources."
            )

        word_count = len(raw_text.split())
        char_count = len(raw_text)
        sensational_cues = len(_SENSATIONAL_PATTERN.findall(cleaned_text))

        explanation = (
            f"Text passed through clean_text_statement (Unicode NFKC, negation preservation, [URL]/[USER] masking). "
            f"Matched {matched_vocab_count} n-grams ({meaningful_hits} content terms). "
            f"Statistical ML Decision: {predicted_label} ({confidence_pct:.1f}% confidence)."
        )

        return {
            "success": True,
            "predicted_label": predicted_label,
            "predicted_short": "FAKE" if pred_class == 1 else "REAL",
            "predicted_class": pred_class,
            "label_class_str": label_class_str,
            "confidence_pct": confidence_pct,
            "real_probability_pct": real_prob_pct,
            "fake_probability_pct": fake_prob_pct,
            "decision_threshold": 0.50,
            "sensational_cues": sensational_cues,
            "is_uncertain": is_uncertain,
            "uncertainty_note": uncertainty_note,
            "matched_vocab_count": matched_vocab_count,
            "meaningful_lexical_hits": meaningful_hits,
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
                "Statistical ML prediction only (TF-IDF + linguistic features + calibrated classifier). "
                "It does not perform external live fact-checking."
            ),
        }

    except Exception as e:
        return {
            "success": False,
            "error": f"Prediction failed during model inference: {str(e)}",
        }


def evaluate_article_pipeline(
    raw_text: str,
    model_id: str = "combined_robust",
    reference_text: Optional[str] = None,
    enable_fact_check: bool = True,
    print_debug: bool = True,
) -> Dict[str, Any]:
    """
    Unified end-to-end prediction & verification pipeline connecting:
    1. ML preprocessing + classification (`predict_news_article`)
    2. Original-source matching, semantic contradiction & external claim check (`verify_article_facts`)
    3. Multi-layer verdict assignment (`combine_ml_and_fact_verification`)
    4. Mandatory 8-step diagnostic debug logging.
    """
    result = predict_news_article(raw_text, model_id=model_id)
    if not result.get("success"):
        return result

    if enable_fact_check or (reference_text and reference_text.strip()):
        try:
            fv_result = verify_article_facts(raw_text, reference_text=reference_text or None)
            combined = combine_ml_and_fact_verification(result, fv_result)
        except Exception as exc:
            fv_result = {
                "external_available": False,
                "internal_contradictions": [],
                "overall_status": "UNAVAILABLE",
                "manipulation_detected": False,
                "source_verification_status": "UNAVAILABLE",
                "status_message": f"Verification fallback triggered ({type(exc).__name__}): {exc}",
                "original_source_comparison": {
                    "original_found": False,
                    "comparison_status": "NO_ORIGINAL_FOUND",
                    "similarity_score": 0.0,
                    "substantive_changes_count": 0,
                    "harmless_changes_count": 0,
                    "change_categories": [],
                    "word_changes": [],
                    "changed_sentences": [],
                    "summary": "Verification check encountered an error; fell back safely.",
                },
                "entities": {"named_entities": [], "dates": [], "statistics": [], "event_actions": []},
                "claims": [],
                "configured_providers": [],
                "active_providers_succeeded": [],
                "provider_errors": [str(exc)],
                "checked_at_utc": "",
            }
            combined = combine_ml_and_fact_verification(result, fv_result)
        result["fact_verification"] = fv_result
        result["combined_assessment"] = combined
    else:
        fv_result = None
        ml_conf_val = float(result.get("confidence_pct", 50.0))
        capped_conf = round(min(ml_conf_val, 50.0), 1)
        unc_reason = (
            "External fact verification was disabled and no original reference text was provided. "
            f"Statistical ML style prediction alone ({result.get('predicted_label')} at {ml_conf_val:.1f}%) "
            "cannot verify factual truth or detect manipulation."
        )
        combined = {
            "ml_prediction": result.get("predicted_short", "REAL"),
            "ml_confidence_pct": ml_conf_val,
            "ml_real_probability_pct": float(result.get("real_probability_pct", 50.0)),
            "ml_fake_probability_pct": float(result.get("fake_probability_pct", 50.0)),
            "fact_verification_result": "NOT_RUN",
            "source_verification_status": "VERIFICATION DISABLED (ML STYLE ONLY)",
            "manipulation_status": "NOT CHECKED",
            "manipulation_detected": False,
            "manipulation_types": [],
            "external_available": False,
            "disagreement_detected": False,
            "disagreement_note": None,
            "evidence_based_assessment": unc_reason,
            "overall_assessment": f"UNVERIFIED (Verification Disabled — ML Style Leaned {result.get('predicted_label')})",
            "overall_badge": "badge-blue",
            "final_verdict": "UNVERIFIED",
            "final_classification": "UNVERIFIED",
            "final_short": "UNVERIFIED",
            "final_class": 3,
            "final_confidence_pct": capped_conf,
            "confidence_score": capped_conf,
            "explanation": unc_reason,
            "original_source": None,
            "specific_changes_detected": [],
            "supporting_verification_sources": [],
            "uncertainty_reason": unc_reason,
            "confidence_explanation": (
                f"Confidence capped at {capped_conf:.1f}% because external verification and source comparison were not run."
            ),
            "verdict_basis": "Verification Disabled (Never Guesses TRUE or FALSE Without Evidence)",
            "verification_layers": {},
        }
        result["fact_verification"] = None
        result["combined_assessment"] = combined

    # Expose canonical 4-label output fields consistently at top level
    result["final_classification"] = combined.get("final_classification", "UNVERIFIED")
    result["confidence_score"] = combined.get("confidence_score", result.get("confidence_pct"))
    result["classification_explanation"] = combined.get("explanation", result.get("explanation"))
    result["original_source"] = combined.get("original_source")
    result["specific_changes_detected"] = combined.get("specific_changes_detected", [])
    result["supporting_verification_sources"] = combined.get("supporting_verification_sources", [])
    result["uncertainty_reason"] = combined.get("uncertainty_reason")

    oc = (fv_result or {}).get("original_source_comparison") or {}
    layers = (combined or {}).get("verification_layers") or {}
    sem_layer = layers.get("semantic_contradiction") or {}

    if fv_result is not None:
        final_verdict = combined.get("final_verdict", "UNVERIFIED")
        orig_match_summary = (
            f"{oc.get('comparison_status', 'NO_ORIGINAL_FOUND')} "
            f"(source={oc.get('source_name') or 'none'}, similarity={oc.get('similarity_score', 0.0)})"
        )
        sem_summary = f"{sem_layer.get('status', 'UNVERIFIED')}: {sem_layer.get('detail', '')}"
        manip_summary = (
            f"{combined.get('manipulation_status', 'N/A')} "
            f"(types={combined.get('manipulation_types') or ['none']}, "
            f"substantive_diffs={oc.get('substantive_changes_count', 0)}, "
            f"harmless_diffs={oc.get('harmless_changes_count', 0)})"
        )
    else:
        final_verdict = "UNVERIFIED"
        orig_match_summary = "NOT RUN (fact check disabled)"
        sem_summary = "NOT RUN (fact check disabled)"
        manip_summary = "NOT RUN (fact check disabled)"

    debug_trace = {
        "1_submitted_article": result["original_text"],
        "2_preprocessed_article": result["cleaned_text"],
        "3_ml_prediction": result["predicted_label"],
        "4_ml_confidence": f"{result['confidence_pct']:.2f}% (Real={result['real_probability_pct']:.2f}%, Fake={result['fake_probability_pct']:.2f}%)",
        "5_original_source_matching_result": orig_match_summary,
        "6_semantic_comparison_result": sem_summary,
        "7_manipulation_detection_result": manip_summary,
        "8_final_verdict": final_verdict,
    }
    result["debug_trace"] = debug_trace

    if print_debug:
        _safe_console_print("\n--- [PREDICTION PIPELINE DEBUG TRACE] ---")
        _safe_console_print(f"1. Submitted article              : {debug_trace['1_submitted_article']}")
        _safe_console_print(f"2. Preprocessed article           : {debug_trace['2_preprocessed_article']}")
        _safe_console_print(f"3. ML prediction                  : {debug_trace['3_ml_prediction']}")
        _safe_console_print(f"4. ML confidence                  : {debug_trace['4_ml_confidence']}")
        _safe_console_print(f"5. Original-source matching result: {debug_trace['5_original_source_matching_result']}")
        _safe_console_print(f"6. Semantic comparison result     : {debug_trace['6_semantic_comparison_result']}")
        _safe_console_print(f"7. Manipulation detection result  : {debug_trace['7_manipulation_detection_result']}")
        _safe_console_print(f"8. Final verdict                  : {debug_trace['8_final_verdict']}")
        _safe_console_print("-----------------------------------------\n")

    return result
