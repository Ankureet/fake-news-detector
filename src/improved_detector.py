"""
Improved Fake News Detection Pipeline (v3).

Fixes key causes of false positives (real -> fake) and false negatives (fake -> real):
1. Restores clear-cut binary ground truth on LIAR (pants-fire/false vs
   mostly-true/true) + verified PHEME rumours (false vs true), avoiding the
   ambiguous half-true / barely-true label noise that degraded validation
   accuracy from 70.6% to 64.1% and inflated FPR to 35.1%.
2. Removes any exact text overlap with official LIAR test.csv from training so
   benchmark evaluations remain strictly leak-free.
3. Removes the 2.0x Real-skewed PHEME domain upweighting and drops high-variance
   sparse Random Forests from sparse 80k+ TF-IDF voting.
4. Evaluates Logistic Regression, Calibrated LinearSVC, Complement Naive Bayes,
   and a Calibrated Soft-Voting Ensemble (LR + CalSVC + ComplementNB) using
   word (1-2) TF-IDF, char_wb (3-5) TF-IDF, and 14 normalized linguistic cues.
5. Uses strictly consistent threshold tau = 0.50 on calibrated probabilities so
   Prediction (REAL vs FAKE) always agrees with which confidence score is > 50%.
"""

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC

from src.config import DEFAULT_RANDOM_SEED
from src.preprocessing import clean_text_statement

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "results" / "models"
CLEANED_DIR = PROJECT_ROOT / "datasets" / "cleaned"

IMPROVED_MODEL_PATH = MODELS_DIR / "combined_robust_v3_pipeline.joblib"
IMPROVED_META_PATH = MODELS_DIR / "combined_robust_v3_meta.json"

# Lightweight neutral filler tokens ignored when counting content hits or rendering explanations
_NEUTRAL_FILLER_TOKENS = {
    "the", "and", "for", "that", "this", "with", "from", "was", "were", "are",
    "have", "has", "had", "been", "will", "would", "could", "their", "they",
    "them", "there", "these", "those", "which", "who", "whom", "what", "when",
    "where", "into", "onto", "upon", "about", "after", "before", "over",
    "under", "between", "through", "during", "while", "more", "most", "some",
    "such", "than", "then", "also", "very", "just", "only", "its", "it",
}

_ATTRIBUTION_PATTERN = re.compile(
    r"\b(according to|confirmed|official statement|published|report|ministry|"
    r"department|committee|court|data|researchers|spokesperson|parliament|"
    r"bill|legislation|survey|record|census|bureau|agency)\b",
    re.IGNORECASE,
)

_SENSATIONAL_PATTERN = re.compile(
    r"\b(shocking|secretly|exposed|miracle|hoax|banned|suppressed|bombshell|"
    r"conspiracy|leaked|cover[- ]?up|mainstream media|viral|they don't want|"
    r"nobody is talking|rigged|stolen|plot|agenda|wake up|breaking exclusive|"
    r"deep state|microchip|plandemic|100% proof)\b",
    re.IGNORECASE,
)

_ABSOLUTIST_PATTERN = re.compile(
    r"\b(always|never|proven|completely|every single|totally|undeniable|"
    r"guaranteed|everyone knows|impossible|zero chance|all scientists)\b",
    re.IGNORECASE,
)

_HEDGE_MODAL_PATTERN = re.compile(
    r"\b(may|might|approximately|estimated|nearly|around|reportedly|"
    r"partially|preliminary|suggests|indicates)\b",
    re.IGNORECASE,
)


class LinguisticFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Extracts 14 non-negative, domain-agnostic linguistic and stylistic features
    from cleaned news text. All features are >= 0 so both linear models and
    ComplementNB operate cleanly without sign violations.
    """

    FEATURE_NAMES = [
        "ling:log_word_count",
        "ling:avg_word_len",
        "ling:type_token_ratio",
        "ling:uppercase_ratio",
        "ling:allcaps_word_ratio",
        "ling:exclamation_density",
        "ling:question_density",
        "ling:digit_token_ratio",
        "ling:quote_density",
        "ling:url_handle_density",
        "ling:attribution_cue_rate",
        "ling:sensational_cue_rate",
        "ling:absolutist_claim_rate",
        "ling:hedge_modal_rate",
    ]

    def fit(self, X, y=None):
        return self

    def get_feature_names_out(self, input_features=None):
        return np.array(self.FEATURE_NAMES, dtype=object)

    def _extract_single(self, text: str) -> List[float]:
        s = "" if text is None else str(text)
        no_placeholders = re.sub(r"\[URL\]|\[USER\]", " ", s)
        words = re.findall(r"[A-Za-z0-9']+", no_placeholders)
        alpha_words = [w for w in words if re.search(r"[A-Za-z]", w)]
        n_words = max(1, len(words))
        n_alpha_words = max(1, len(alpha_words))

        letters = [ch for ch in no_placeholders if ch.isalpha()]
        n_letters = max(1, len(letters))
        upper_letters = sum(1 for ch in letters if ch.isupper())

        allcaps_words = sum(1 for w in alpha_words if len(w) >= 2 and w.isupper())
        digit_tokens = sum(1 for w in words if any(ch.isdigit() for ch in w))

        url_hits = len(re.findall(r"\[URL\]|\[USER\]", s))
        excl_hits = s.count("!")
        ques_hits = s.count("?")
        quote_hits = s.count('"') + s.count("'")

        attr_hits = len(_ATTRIBUTION_PATTERN.findall(no_placeholders))
        sens_hits = len(_SENSATIONAL_PATTERN.findall(no_placeholders))
        abs_hits = len(_ABSOLUTIST_PATTERN.findall(no_placeholders))
        hedge_hits = len(_HEDGE_MODAL_PATTERN.findall(no_placeholders))

        unique_lower = len({w.lower() for w in alpha_words})
        avg_len = sum(len(w) for w in alpha_words) / n_alpha_words

        return [
            math.log1p(len(words)),
            avg_len,
            unique_lower / n_alpha_words,
            upper_letters / n_letters,
            allcaps_words / n_alpha_words,
            excl_hits / n_words,
            ques_hits / n_words,
            digit_tokens / n_words,
            quote_hits / n_words,
            url_hits / n_words,
            attr_hits / n_words,
            sens_hits / n_words,
            abs_hits / n_words,
            hedge_hits / n_words,
        ]

    def transform(self, X) -> np.ndarray:
        rows = [self._extract_single(item) for item in X]
        return np.asarray(rows, dtype=np.float64)


def count_meaningful_lexical_hits(
    cleaned_text: str,
    word_vectorizer: TfidfVectorizer,
) -> int:
    """Counts matched TF-IDF word n-grams containing at least one non-filler word."""
    vec = word_vectorizer.transform([cleaned_text])
    if vec.nnz == 0:
        return 0
    feature_names = word_vectorizer.get_feature_names_out()
    meaningful = 0
    for idx in vec.indices:
        tok = str(feature_names[idx]).strip().lower()
        parts = tok.split()
        if any(p not in _NEUTRAL_FILLER_TOKENS for p in parts):
            meaningful += 1
    return meaningful


def load_training_dataframe(cleaned_dir: Path = CLEANED_DIR) -> pd.DataFrame:
    """
    Loads clear-cut LIAR claims (train.csv + valid.csv, excluding any exact overlap
    with test.csv) + verified PHEME rumours with balanced domain representation.
    """
    test_texts = set()
    test_path = cleaned_dir / "test.csv"
    if test_path.exists():
        df_test = pd.read_csv(test_path)
        t_col = "cleaned_statement" if "cleaned_statement" in df_test.columns else "statement"
        test_texts = set(df_test[t_col].fillna("").astype(str).apply(clean_text_statement))

    frames = []

    clear_liar_map = {
        "pants-fire": 1,
        "false": 1,
        "mostly-true": 0,
        "true": 0,
    }

    for fname in ["train.csv", "valid.csv"]:
        fpath = cleaned_dir / fname
        if fpath.exists():
            df = pd.read_csv(fpath)
            if "original_label" in df.columns:
                orig = df["original_label"].astype(str).str.strip().str.lower()
                mask = orig.isin(clear_liar_map.keys())
                sub = df.loc[mask].copy()
                sub["y"] = orig.loc[mask].map(clear_liar_map).astype(int)
            else:
                sub = df.copy()
                sub["y"] = sub["label"].astype(int)

            text_col = "cleaned_statement" if "cleaned_statement" in sub.columns else "statement"
            sub["text_clean"] = sub[text_col].fillna("").astype(str).apply(clean_text_statement)
            sub = sub[sub["text_clean"].str.len() >= 10]
            if test_texts:
                sub = sub[~sub["text_clean"].isin(test_texts)]
            sub["domain"] = "liar"
            sub["event_group"] = [f"liar_{i}" for i in range(len(sub))]
            frames.append(sub[["text_clean", "y", "domain", "event_group"]])

    pheme_path = cleaned_dir / "pheme_cleaned.csv"
    if pheme_path.exists():
        pdf = pd.read_csv(pheme_path)
        text_col = "cleaned_statement" if "cleaned_statement" in pdf.columns else "statement"
        pdf["text_clean"] = pdf[text_col].fillna("").astype(str).apply(clean_text_statement)
        pdf["y"] = pdf["label"].astype(int)
        pdf = pdf[pdf["text_clean"].str.len() >= 10]
        if test_texts:
            pdf = pdf[~pdf["text_clean"].isin(test_texts)]
        pdf["domain"] = "pheme"
        if "event" in pdf.columns:
            pdf["event_group"] = "pheme_" + pdf["event"].fillna("unknown").astype(str)
        else:
            pdf["event_group"] = [f"pheme_{i}" for i in range(len(pdf))]
        frames.append(pdf[["text_clean", "y", "domain", "event_group"]])

    # 3. Optional live verified news records (synced from credible Tier 1-4 feeds)
    live_path = cleaned_dir / "live_verified_news.csv"
    if live_path.exists():
        try:
            ldf = pd.read_csv(live_path)
            if not ldf.empty and "cleaned_statement" in ldf.columns and "label" in ldf.columns:
                raw_live = ldf["cleaned_statement"].fillna("").astype(str)
                raw_live = raw_live.str.replace(
                    r"^(?:fact[- ]?check|debunk(?:ed)?|hoax alert|viral claim|fake news alert)\s*[:-]\s*",
                    "",
                    regex=True,
                    case=False,
                )
                ldf["text_clean"] = raw_live.apply(clean_text_statement)
                ldf["y"] = ldf["label"].astype(int)
                ldf = ldf[ldf["text_clean"].str.len() >= 15]
                if test_texts:
                    ldf = ldf[~ldf["text_clean"].isin(test_texts)]
                live_fake = ldf[ldf["y"] == 1]
                live_real = ldf[ldf["y"] == 0]
                # Require both classes in live data to prevent temporal-only shortcutting
                if len(live_fake) >= 2 and len(live_real) >= 2:
                    cap_real = min(len(live_real), max(len(live_fake) * 2, 40))
                    live_real = live_real.iloc[-cap_real:]
                    live_sub = pd.concat([live_real, live_fake], ignore_index=True)
                    live_sub["domain"] = "live_verified"
                    live_sub["event_group"] = [f"live_{i}" for i in range(len(live_sub))]
                    frames.append(live_sub[["text_clean", "y", "domain", "event_group"]])
        except Exception:
            pass

    if not frames:
        raise FileNotFoundError(
            f"Cleaned datasets not found in '{cleaned_dir}'. Run preprocessing first."
        )

    combined = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["text_clean"])
        .reset_index(drop=True)
    )
    return combined


def build_shared_feature_union() -> FeatureUnion:
    """Builds the word + char TF-IDF + non-negative linguistic FeatureUnion."""
    return FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 3),
                    token_pattern=r"(?u)\b\w+\b",
                    min_df=2,
                    max_features=60000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    norm="l2",
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_features=35000,
                    sublinear_tf=True,
                    norm="l2",
                ),
            ),
            (
                "ling_pipe",
                Pipeline([
                    ("ling", LinguisticFeatureTransformer()),
                    ("scaler", MaxAbsScaler()),
                ]),
            ),
        ],
        transformer_weights={
            "word_tfidf": 1.0,
            "char_tfidf": 0.8,
            "ling_pipe": 0.45,
        },
    )


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    """Computes full classification metrics including FPR and FNR."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "fake_precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "fake_recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "fake_f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "real_precision": round(float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "real_recall": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "false_positive_rate": round(float(fpr), 4),
        "false_negative_rate": round(float(fnr), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def _compute_balanced_sample_weights(df_slice: pd.DataFrame) -> np.ndarray:
    """
    Computes inverse (domain, label) sample weights so neither LIAR nor PHEME
    and neither Real (0) nor Fake (1) overwhelms the probability calibration.
    """
    keys = df_slice["domain"] + "_" + df_slice["y"].astype(str)
    counts = keys.value_counts().to_dict()
    mean_count = float(len(df_slice)) / max(1, len(counts))
    return np.array([mean_count / counts[k] for k in keys], dtype=np.float64)


def train_and_validate_improved_model(
    cleaned_dir: Path = CLEANED_DIR,
    model_path: Path = IMPROVED_MODEL_PATH,
    meta_path: Path = IMPROVED_META_PATH,
) -> Dict[str, Any]:
    """
    Trains candidate classifiers (Logistic Regression, Calibrated LinearSVC,
    Complement Naive Bayes, and Calibrated Soft-Voting Ensemble) on clear-cut
    LIAR + PHEME data, evaluates strictly on the held-out stratified validation
    fold at consistent probability cutoff 0.50, and saves the highest-F1 pipeline.
    """
    df = load_training_dataframe(cleaned_dir)
    pheme_mask = df["domain"] == "pheme"
    pheme_df = df[pheme_mask].reset_index(drop=True)
    other_df = df[~pheme_mask].reset_index(drop=True)

    train_parts: List[pd.DataFrame] = []
    val_parts: List[pd.DataFrame] = []

    if len(other_df) >= 10:
        other_strat = other_df["domain"] + "_" + other_df["y"].astype(str)
        o_tr, o_va = train_test_split(
            other_df,
            test_size=0.15,
            stratify=other_strat,
            random_state=DEFAULT_RANDOM_SEED,
        )
        train_parts.append(o_tr)
        val_parts.append(o_va)

    if len(pheme_df) >= 10 and pheme_df["event_group"].nunique() >= 5:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=DEFAULT_RANDOM_SEED)
        tr_idx, va_idx = next(sgkf.split(pheme_df["text_clean"], pheme_df["y"], pheme_df["event_group"]))
        if pheme_df.iloc[va_idx]["y"].nunique() >= 2 and pheme_df.iloc[tr_idx]["y"].nunique() >= 2:
            train_parts.append(pheme_df.iloc[tr_idx])
            val_parts.append(pheme_df.iloc[va_idx])
        else:
            p_tr, p_va = train_test_split(
                pheme_df,
                test_size=0.15,
                stratify=pheme_df["y"],
                random_state=DEFAULT_RANDOM_SEED,
            )
            train_parts.append(p_tr)
            val_parts.append(p_va)
    elif len(pheme_df) >= 10:
        p_tr, p_va = train_test_split(
            pheme_df,
            test_size=0.15,
            stratify=pheme_df["y"],
            random_state=DEFAULT_RANDOM_SEED,
        )
        train_parts.append(p_tr)
        val_parts.append(p_va)

    train_df = pd.concat(train_parts, ignore_index=True)
    val_df = pd.concat(val_parts, ignore_index=True)

    X_tr = train_df["text_clean"].values
    y_tr = train_df["y"].values
    w_tr = _compute_balanced_sample_weights(train_df)

    X_va = val_df["text_clean"].values
    y_va = val_df["y"].values

    feature_union = build_shared_feature_union()
    X_tr_mat = feature_union.fit_transform(X_tr, y_tr)
    X_va_mat = feature_union.transform(X_va)

    candidates: Dict[str, Any] = {}
    candidate_results: Dict[str, Dict[str, Any]] = {}

    # 1. Logistic Regression (grid over C)
    best_lr_c = 2.0
    best_lr_f1 = -1.0
    best_lr_clf = None
    for c_val in [0.5, 1.0, 2.0, 5.0, 10.0]:
        lr = LogisticRegression(
            C=c_val,
            class_weight=None,
            max_iter=2000,
            solver="lbfgs",
            random_state=DEFAULT_RANDOM_SEED,
        )
        lr.fit(X_tr_mat, y_tr, sample_weight=w_tr)
        lr_preds = lr.predict(X_va_mat)
        score = float(f1_score(y_va, lr_preds, average="macro", zero_division=0))
        if score > best_lr_f1:
            best_lr_f1 = score
            best_lr_c = c_val
            best_lr_clf = lr

    candidates[f"LogisticRegression(C={best_lr_c})"] = best_lr_clf

    # 2. Calibrated LinearSVC (grid over C)
    best_svc_c = 0.5
    best_svc_f1 = -1.0
    best_svc_clf = None
    for c_val in [0.25, 0.5, 1.0, 2.0]:
        cal_svc = CalibratedClassifierCV(
            LinearSVC(C=c_val, max_iter=3000, random_state=DEFAULT_RANDOM_SEED),
            cv=5,
            method="sigmoid",
        )
        cal_svc.fit(X_tr_mat, y_tr, sample_weight=w_tr)
        svc_preds = cal_svc.predict(X_va_mat)
        score = float(f1_score(y_va, svc_preds, average="macro", zero_division=0))
        if score > best_svc_f1:
            best_svc_f1 = score
            best_svc_c = c_val
            best_svc_clf = cal_svc

    candidates[f"CalibratedLinearSVC(C={best_svc_c})"] = best_svc_clf

    # 3. Complement Naive Bayes (grid over alpha)
    best_nb_alpha = 0.5
    best_nb_f1 = -1.0
    best_nb_clf = None
    for alpha_val in [0.1, 0.5, 1.0]:
        nb = ComplementNB(alpha=alpha_val)
        nb.fit(X_tr_mat, y_tr, sample_weight=w_tr)
        nb_preds = nb.predict(X_va_mat)
        score = float(f1_score(y_va, nb_preds, average="macro", zero_division=0))
        if score > best_nb_f1:
            best_nb_f1 = score
            best_nb_alpha = alpha_val
            best_nb_clf = nb

    candidates[f"ComplementNB(alpha={best_nb_alpha})"] = best_nb_clf

    # 4. Calibrated Soft-Voting Ensemble (LR + Calibrated LinearSVC + ComplementNB)
    lr_ens = LogisticRegression(
        C=best_lr_c,
        class_weight=None,
        max_iter=2000,
        solver="lbfgs",
        random_state=DEFAULT_RANDOM_SEED,
    )
    svc_ens = CalibratedClassifierCV(
        LinearSVC(C=best_svc_c, max_iter=3000, random_state=DEFAULT_RANDOM_SEED),
        cv=5,
        method="sigmoid",
    )
    nb_ens = ComplementNB(alpha=best_nb_alpha)
    voting_clf = VotingClassifier(
        estimators=[("lr", lr_ens), ("svc", svc_ens), ("nb", nb_ens)],
        voting="soft",
        weights=[2.0, 2.0, 1.0],
    )
    voting_clf.fit(X_tr_mat, y_tr, sample_weight=w_tr)
    candidates["SoftVotingEnsemble(LR+CalSVC+ComplementNB)"] = voting_clf

    best_name = None
    best_clf = None
    best_macro_f1 = -1.0
    best_val_metrics = None

    for name, clf in candidates.items():
        probs = clf.predict_proba(X_va_mat)
        classes = list(clf.classes_)
        fake_idx = classes.index(1)
        fake_probs = probs[:, fake_idx]

        # Enforce consistent probability cutoff 0.50 so prediction always matches argmax(Real, Fake)
        preds = (fake_probs >= 0.50).astype(int)
        metrics = compute_binary_metrics(y_va, preds)
        candidate_results[name] = metrics

        if metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = metrics["macro_f1"]
            best_name = name
            best_clf = clf
            best_val_metrics = metrics

    final_pipeline = Pipeline([
        ("features", feature_union),
        ("clf", best_clf),
    ])

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, model_path)

    meta = {
        "model_version": "combined_robust_v3",
        "selected_classifier": best_name,
        "optimal_c": best_lr_c,
        "decision_threshold": 0.50,
        "validation_macro_f1": best_val_metrics["macro_f1"],
        "validation_accuracy": best_val_metrics["accuracy"],
        "validation_macro_precision": best_val_metrics["macro_precision"],
        "validation_macro_recall": best_val_metrics["macro_recall"],
        "validation_fake_recall": best_val_metrics["fake_recall"],
        "validation_real_recall": best_val_metrics["real_recall"],
        "validation_fnr": best_val_metrics["false_negative_rate"],
        "validation_fpr": best_val_metrics["false_positive_rate"],
        "validation_confusion_matrix": best_val_metrics["confusion_matrix"],
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "candidate_comparison": candidate_results,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return meta
