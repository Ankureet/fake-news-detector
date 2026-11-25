"""
Dataset Quality and Bias Audit Module.

Conducts rigorous quality, bias, and shortcut vulnerability audits on the LIAR dataset:
1. Dataset size, shape, and missing-value analysis (with unavailable metadata distinction).
2. Duplicate detection via SHA-256 hashes (including cross-split train/test leakage).
3. Near-duplicate detection using MinHash and LSH (Jaccard similarity >= 0.8).
4. Class balance and entropy analysis.
5. Source concentration (Top sources, Gini coefficient, Herfindahl-Hirschman Index).
6. Source Shannon entropy.
7. Label-source dependence analysis (Chi-square test, Cramer's V, Mutual Information).
8. Topic distribution comparison via Jensen-Shannon Divergence (JSD).
9. Lexical Pointwise Mutual Information (PMI) for detecting shortcut vocabulary.
10. Automated generation of publication-grade charts and an executive Markdown report.
"""

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import matplotlib
matplotlib.use("Agg")  # Headless backend for server/script execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.config import (
    DATASETS_CLEANED_DIR,
    DEFAULT_RANDOM_SEED,
    RESULTS_AUDIT_DIR,
    RESULTS_GRAPHS_DIR,
)
from src.minhash_lsh import MinHashLSH
from src.utils.seed import fix_seed


# -----------------------------------------------------------------------------
# 1. Size & Missing Value Audit
# -----------------------------------------------------------------------------
def audit_dataset_size_and_missing(
    splits: Dict[str, pd.DataFrame]
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Computes total records, feature completeness, and distinguishes between
    missing values and systematically unavailable metadata.
    """
    size_stats: Dict[str, Any] = {"splits": {}, "total_records": 0}
    missing_records = []

    for split_name, df in splits.items():
        n_rows, n_cols = df.shape
        size_stats["total_records"] += n_rows

        size_stats["splits"][split_name] = {
            "records": n_rows,
            "columns": n_cols,
            "memory_kb": round(df.memory_usage(deep=True).sum() / 1024, 2),
        }

        for col in df.columns:
            # Count nulls or explicit 'unknown' strings
            is_na_count = int(df[col].isna().sum())
            is_unknown_count = int((df[col].astype(str).str.lower() == "unknown").sum())
            total_missing = is_na_count + is_unknown_count
            pct = round((total_missing / n_rows) * 100, 2) if n_rows > 0 else 0.0

            # Distinguish systematically unavailable metadata (e.g. timestamp in LIAR TSV)
            metadata_status = "Available Feature"
            if col == "timestamp":
                metadata_status = "Systematically Unavailable in Raw Benchmark"

            missing_records.append({
                "split": split_name,
                "column": col,
                "null_count": is_na_count,
                "unknown_count": is_unknown_count,
                "total_missing": total_missing,
                "missing_pct": pct,
                "status": metadata_status,
            })

    missing_df = pd.DataFrame(missing_records)
    return size_stats, missing_df


# -----------------------------------------------------------------------------
# 2. Exact Duplicate & Data Leakage Detection
# -----------------------------------------------------------------------------
def audit_exact_duplicates(
    splits: Dict[str, pd.DataFrame], text_col: str = "cleaned_statement"
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Detects exact duplicate statements using SHA-256 hashes, auditing both
    within-split redundancy and cross-split train-to-test leakage.
    """
    all_rows = []
    for split_name, df in splits.items():
        sub = df.copy()
        sub["split_origin"] = split_name
        all_rows.append(sub)

    combined = pd.concat(all_rows, ignore_index=True)

    # Compute SHA-256 hashes of normalized statement text
    combined["text_hash"] = combined[text_col].apply(
        lambda t: hashlib.sha256(str(t).strip().lower().encode("utf-8")).hexdigest()
    )

    # Within-split duplicate counts
    split_dup_counts = {}
    for split_name in splits.keys():
        sub_df = combined[combined["split_origin"] == split_name]
        dups_in_split = int(sub_df.duplicated(subset=["text_hash"]).sum())
        split_dup_counts[split_name] = dups_in_split

    # Cross-split verbatim leakage check (Train vs Valid/Test)
    train_hashes = set(combined[combined["split_origin"] == "train"]["text_hash"])
    leakage_records = []

    for eval_split in ["valid", "test"]:
        if eval_split in splits:
            eval_df = combined[combined["split_origin"] == eval_split]
            leaked_mask = eval_df["text_hash"].isin(train_hashes)
            leaked_df = eval_df[leaked_mask]

            for _, row in leaked_df.iterrows():
                leakage_records.append({
                    "eval_split": eval_split,
                    "id": row.get("id", "N/A"),
                    "statement": row.get(text_col, ""),
                    "label": row.get("label", "N/A"),
                    "original_label": row.get("original_label", "N/A"),
                })

    leakage_df = pd.DataFrame(leakage_records)

    exact_summary = {
        "within_split_duplicates": split_dup_counts,
        "total_verbatim_cross_leakage_count": len(leakage_df),
        "leakage_breakdown": {
            "valid_leaked": int((leakage_df["eval_split"] == "valid").sum()) if not leakage_df.empty else 0,
            "test_leaked": int((leakage_df["eval_split"] == "test").sum()) if not leakage_df.empty else 0,
        },
    }

    return leakage_df, exact_summary


# -----------------------------------------------------------------------------
# 3. Near-Duplicate Detection via MinHash/LSH
# -----------------------------------------------------------------------------
def audit_near_duplicates(
    splits: Dict[str, pd.DataFrame],
    text_col: str = "cleaned_statement",
    threshold: float = 0.8,
    max_records: int = 5000,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Executes MinHash and Locality-Sensitive Hashing to detect near-duplicate
    statements with Jaccard similarity >= threshold.
    """
    lsh = MinHashLSH(num_perm=100, threshold=threshold, shingle_k=3)
    text_lookup: Dict[str, str] = {}

    # Index train split records (capped at max_records for rapid computation)
    train_df = splits.get("train", pd.DataFrame())
    if len(train_df) > max_records:
        train_df = train_df.head(max_records)

    for _, row in train_df.iterrows():
        doc_id = str(row.get("id", str(_)))
        text = str(row.get(text_col, ""))
        text_lookup[doc_id] = text
        lsh.insert(doc_id, text)

    near_dups = lsh.find_near_duplicates(text_lookup)
    near_dups_df = pd.DataFrame(near_dups)

    summary = {
        "evaluated_records": len(train_df),
        "threshold": threshold,
        "near_duplicate_pairs_found": len(near_dups),
    }

    return near_dups_df, summary


# -----------------------------------------------------------------------------
# 4. Class Distribution & Imbalance
# -----------------------------------------------------------------------------
def audit_class_distribution(
    splits: Dict[str, pd.DataFrame]
) -> Dict[str, Any]:
    """
    Calculates class counts, proportions, imbalance ratio, and Shannon entropy.
    """
    class_metrics = {}

    for split_name, df in splits.items():
        total = len(df)
        fake_count = int((df["label"] == 1).sum())
        real_count = int((df["label"] == 0).sum())

        p_fake = fake_count / total if total > 0 else 0.0
        p_real = real_count / total if total > 0 else 0.0

        # Class entropy: H(Y) = - sum(p * log2(p))
        entropy = 0.0
        for p in [p_fake, p_real]:
            if p > 0:
                entropy -= p * math.log2(p)

        # Imbalance ratio: max / min
        min_c = min(fake_count, real_count)
        max_c = max(fake_count, real_count)
        imbalance_ratio = round(max_c / min_c, 3) if min_c > 0 else float("inf")

        class_metrics[split_name] = {
            "total": total,
            "fake_count": fake_count,
            "real_count": real_count,
            "fake_pct": round(p_fake * 100, 2),
            "real_pct": round(p_real * 100, 2),
            "imbalance_ratio": imbalance_ratio,
            "class_entropy_bits": round(entropy, 4),
        }

    return class_metrics


# -----------------------------------------------------------------------------
# 5. Source Concentration & Entropy Analysis
# -----------------------------------------------------------------------------
def audit_source_concentration(
    df: pd.DataFrame, source_col: str = "speaker"
) -> Dict[str, Any]:
    """
    Quantifies source concentration, Herfindahl-Hirschman Index (HHI),
    Gini coefficient, and Shannon entropy across speakers.
    """
    sources = df[source_col].astype(str).str.strip().str.lower()
    sources = sources[sources != "unknown"]

    total_valid = len(sources)
    if total_valid == 0:
        return {"error": "No valid sources found."}

    counts = sources.value_counts()
    n_unique = len(counts)
    proportions = counts / total_valid

    # 1. Source Shannon Entropy: H(S) = - sum(p * log2(p))
    entropy = -float(np.sum(proportions * np.log2(proportions)))
    max_entropy = math.log2(n_unique) if n_unique > 1 else 1.0
    normalized_entropy = round(entropy / max_entropy, 4)

    # 2. Herfindahl-Hirschman Index (HHI) = sum(s_i^2) where s_i is percentage
    hhi = float(np.sum((proportions * 100) ** 2))

    # 3. Gini Coefficient of source frequency distribution
    vals = np.sort(counts.values).astype(float)
    n = len(vals)
    index = np.arange(1, n + 1)
    gini = float((2 * np.sum(index * vals) - (n + 1) * np.sum(vals)) / (n * np.sum(vals)))

    top_10 = [
        {"speaker": k, "count": int(v), "share_pct": round((v / total_valid) * 100, 2)}
        for k, v in counts.head(10).items()
    ]

    return {
        "unique_sources": n_unique,
        "total_source_instances": total_valid,
        "shannon_entropy_bits": round(entropy, 4),
        "normalized_entropy": normalized_entropy,
        "herfindahl_index_hhi": round(hhi, 2),
        "gini_coefficient": round(gini, 4),
        "top_10_sources": top_10,
    }


# -----------------------------------------------------------------------------
# 6. Source-Label Dependence Analysis
# -----------------------------------------------------------------------------
def audit_source_label_dependence(
    df: pd.DataFrame, source_col: str = "speaker", min_count: int = 15
) -> Dict[str, Any]:
    """
    Evaluates whether knowing the speaker/source leaks the veracity label,
    computing Chi-Square test, Cramer's V, and Mutual Information.
    """
    valid = df[[source_col, "label"]].dropna().copy()
    valid[source_col] = valid[source_col].astype(str).str.strip().str.lower()
    valid = valid[valid[source_col] != "unknown"]

    # Filter to frequent speakers to ensure valid contingency table cell counts
    speaker_counts = valid[source_col].value_counts()
    frequent_speakers = speaker_counts[speaker_counts >= min_count].index
    filtered = valid[valid[source_col].isin(frequent_speakers)]

    if len(filtered) == 0 or len(frequent_speakers) < 2:
        return {"status": "Insufficient frequent sources for robust Chi-square test."}

    contingency = pd.crosstab(filtered[source_col], filtered["label"])

    # Chi-Square test of independence
    chi2, p_val, dof, _ = stats.chi2_contingency(contingency)

    # Cramer's V: sqrt(chi2 / (n * min(r-1, c-1)))
    n_obs = contingency.values.sum()
    min_dim = min(contingency.shape) - 1
    cramers_v = math.sqrt(chi2 / (n_obs * min_dim)) if (n_obs > 0 and min_dim > 0) else 0.0

    # Mutual Information: I(S; Y) = H(Y) - H(Y | S)
    p_y = filtered["label"].value_counts(normalize=True)
    h_y = -sum(p * math.log2(p) for p in p_y)

    cond_h = 0.0
    for spk, spk_df in filtered.groupby(source_col):
        p_s = len(spk_df) / len(filtered)
        p_y_given_s = spk_df["label"].value_counts(normalize=True)
        h_y_s = -sum(p * math.log2(p) for p in p_y_given_s if p > 0)
        cond_h += p_s * h_y_s

    mutual_info = max(0.0, h_y - cond_h)

    return {
        "speakers_evaluated": len(frequent_speakers),
        "total_statements_evaluated": int(n_obs),
        "chi2_statistic": round(float(chi2), 2),
        "p_value": float(p_val),
        "degrees_of_freedom": int(dof),
        "cramers_v": round(float(cramers_v), 4),
        "mutual_information_bits": round(float(mutual_info), 4),
        "shortcut_risk": (
            "HIGH (Models can exploit speaker identity as a spurious shortcut)"
            if cramers_v > 0.25 and p_val < 0.05
            else "MODERATE to LOW"
        ),
    }


# -----------------------------------------------------------------------------
# 7. Topic Distribution & Jensen-Shannon Divergence
# -----------------------------------------------------------------------------
def audit_topic_distribution(
    df: pd.DataFrame, subject_col: str = "subject"
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Extracts multi-label topic tags, computes topic distributions for Fake vs Real,
    and calculates Jensen-Shannon Divergence (JSD).
    """
    topic_data = []
    for _, row in df.iterrows():
        label = row.get("label")
        subj = str(row.get(subject_col, ""))
        if subj and subj.lower() != "unknown":
            tags = [t.strip().lower() for t in subj.split(",") if t.strip()]
            for t in tags:
                topic_data.append({"topic": t, "label": label})

    if not topic_data:
        return {"error": "No subject topics found."}, pd.DataFrame()

    topic_df = pd.DataFrame(topic_data)

    # Topic counts for Fake (1) and Real (0)
    fake_topics = topic_df[topic_df["label"] == 1]["topic"].value_counts()
    real_topics = topic_df[topic_df["label"] == 0]["topic"].value_counts()

    all_vocab = sorted(list(set(fake_topics.index).union(set(real_topics.index))))

    # Probability vectors with Laplace smoothing
    p_fake = np.array([fake_topics.get(t, 0) + 1 for t in all_vocab], dtype=float)
    p_fake /= p_fake.sum()

    q_real = np.array([real_topics.get(t, 0) + 1 for t in all_vocab], dtype=float)
    q_real /= q_real.sum()

    # Jensen-Shannon Divergence: JSD(P || Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M)
    m = 0.5 * (p_fake + q_real)
    kl_p_m = stats.entropy(p_fake, m, base=2)
    kl_q_m = stats.entropy(q_real, m, base=2)
    jsd = 0.5 * kl_p_m + 0.5 * kl_q_m

    # Comparison table for top topics
    top_topics_summary = []
    for t in all_vocab:
        cnt_f = int(fake_topics.get(t, 0))
        cnt_r = int(real_topics.get(t, 0))
        top_topics_summary.append({
            "topic": t,
            "fake_count": cnt_f,
            "real_count": cnt_r,
            "total_count": cnt_f + cnt_r,
            "fake_ratio": round(cnt_f / (cnt_f + cnt_r), 3) if (cnt_f + cnt_r) > 0 else 0.0,
        })

    top_topics_df = pd.DataFrame(top_topics_summary).sort_values(by="total_count", ascending=False)

    summary = {
        "unique_topics": len(all_vocab),
        "jensen_shannon_divergence": round(float(jsd), 4),
        "divergence_interpretation": (
            "Moderate topic shift between Fake and Real statements"
            if jsd > 0.05
            else "Low topic shift (Fake and Real discuss similar themes)"
        ),
    }

    return summary, top_topics_df


# -----------------------------------------------------------------------------
# 8. Lexical Pointwise Mutual Information (PMI) Shortcut Analysis
# -----------------------------------------------------------------------------
def audit_lexical_pmi_shortcuts(
    df: pd.DataFrame,
    text_col: str = "cleaned_statement",
    min_freq: int = 15,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Computes Pointwise Mutual Information (PMI) for vocabulary words:
    PMI(w, y) = log2( P(w, y) / (P(w) * P(y)) )
    Identifies high-PMI words that can act as lexical shortcuts.
    """
    # Simple stopword list to prevent grammatical stopword noise
    basic_stopwords = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "up", "about", "into", "over", "after",
        "is", "are", "was", "were", "be", "been", "being", "have", "has",
        "had", "do", "does", "did", "that", "this", "these", "those", "it",
        "its", "as", "if", "url", "user", "says", "percent", "state", "said",
    }

    word_label_counts: Dict[str, Counter] = {}
    total_docs = len(df)
    n_fake = int((df["label"] == 1).sum())
    n_real = int((df["label"] == 0).sum())

    for _, row in df.iterrows():
        label = row.get("label")
        text = str(row.get(text_col, "")).lower()
        # Extract alphabetic tokens
        tokens = set(re.findall(r"\b[a-z]{3,}\b", text)) - basic_stopwords

        for token in tokens:
            if token not in word_label_counts:
                word_label_counts[token] = Counter()
            word_label_counts[token][label] += 1

    pmi_records = []
    p_fake_prior = n_fake / total_docs
    p_real_prior = n_real / total_docs

    for word, counts in word_label_counts.items():
        total_w = counts[0] + counts[1]
        if total_w < min_freq:
            continue

        p_w = total_w / total_docs

        # Laplace-smoothed joint probabilities
        p_w_fake = (counts[1] + 1) / (total_docs + 2)
        p_w_real = (counts[0] + 1) / (total_docs + 2)

        pmi_fake = math.log2(p_w_fake / (p_w * p_fake_prior))
        pmi_real = math.log2(p_w_real / (p_w * p_real_prior))

        pmi_records.append({
            "word": word,
            "total_frequency": total_w,
            "fake_occurrences": counts[1],
            "real_occurrences": counts[0],
            "pmi_fake": round(pmi_fake, 4),
            "pmi_real": round(pmi_real, 4),
        })

    pmi_df = pd.DataFrame(pmi_records)
    if pmi_df.empty:
        return pd.DataFrame(), {"error": "No words met minimum frequency threshold."}

    top_fake_shortcuts = pmi_df.sort_values(by="pmi_fake", ascending=False).head(15)
    top_real_shortcuts = pmi_df.sort_values(by="pmi_real", ascending=False).head(15)

    summary = {
        "vocabulary_evaluated": len(pmi_df),
        "top_10_fake_shortcut_words": top_fake_shortcuts[["word", "pmi_fake", "fake_occurrences"]].head(10).to_dict("records"),
        "top_10_real_shortcut_words": top_real_shortcuts[["word", "pmi_real", "real_occurrences"]].head(10).to_dict("records"),
    }

    return pmi_df, summary


# -----------------------------------------------------------------------------
# 9. Plotting & Visualizations
# -----------------------------------------------------------------------------
def generate_audit_visualizations(
    class_metrics: Dict[str, Any],
    missing_df: pd.DataFrame,
    source_stats: Dict[str, Any],
    exact_summary: Dict[str, Any],
    near_summary: Dict[str, Any],
    top_topics_df: pd.DataFrame,
    pmi_df: pd.DataFrame,
    output_dir: Path,
) -> List[Path]:
    """
    Renders and saves 6 publication-grade figures to results/graphs/.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_graphs: List[Path] = []
    sns.set_theme(style="whitegrid", font="sans-serif")

    # 1. Class Distribution Chart
    fig, ax = plt.subplots(figsize=(8, 5))
    splits_order = [s for s in ["train", "valid", "test"] if s in class_metrics]
    fake_counts = [class_metrics[s]["fake_count"] for s in splits_order]
    real_counts = [class_metrics[s]["real_count"] for s in splits_order]

    x = np.arange(len(splits_order))
    width = 0.35

    ax.bar(x - width / 2, fake_counts, width, label="Fake (1)", color="#e74c3c", alpha=0.85)
    ax.bar(x + width / 2, real_counts, width, label="Real (0)", color="#2ecc71", alpha=0.85)

    ax.set_ylabel("Number of Statements", fontsize=11, fontweight="bold")
    ax.set_title("Class Distribution Across Dataset Splits", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([s.upper() for s in splits_order], fontsize=11)
    ax.legend(frameon=True)
    plt.tight_layout()
    p1 = output_dir / "class_distribution.png"
    plt.savefig(p1, dpi=300)
    plt.close()
    saved_graphs.append(p1)

    # 2. Missing Values & Feature Completeness Chart
    fig, ax = plt.subplots(figsize=(10, 6))
    train_missing = missing_df[missing_df["split"] == "train"].copy()
    train_missing = train_missing.sort_values(by="missing_pct", ascending=True)

    colors = ["#95a5a6" if s == "Available Feature" else "#e67e22" for s in train_missing["status"]]
    bars = ax.barh(train_missing["column"], train_missing["missing_pct"], color=colors)
    ax.set_xlabel("Missing / Unknown Percentage (%)", fontsize=11, fontweight="bold")
    ax.set_title("Feature Completeness & Unavailable Metadata (Train Split)", fontsize=13, fontweight="bold")

    # Add custom legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#95a5a6", label="Missing in Existing Feature"),
        Patch(facecolor="#e67e22", label="Systematically Unavailable in Raw TSV (No Fake Data)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", frameon=True)
    plt.tight_layout()
    p2 = output_dir / "missing_values.png"
    plt.savefig(p2, dpi=300)
    plt.close()
    saved_graphs.append(p2)

    # 3. Source Distribution Chart (Top 15 Speakers)
    fig, ax = plt.subplots(figsize=(10, 6))
    top_speakers = source_stats.get("top_10_sources", [])
    if top_speakers:
        spk_names = [s["speaker"].title() for s in top_speakers]
        spk_counts = [s["count"] for s in top_speakers]
        ax.barh(spk_names[::-1], spk_counts[::-1], color="#3498db", alpha=0.9)
        ax.set_xlabel("Statement Count", fontsize=11, fontweight="bold")
        ax.set_title(
            f"Top Source Concentration (Gini = {source_stats.get('gini_coefficient', 'N/A')}, "
            f"HHI = {source_stats.get('herfindahl_index_hhi', 'N/A')})",
            fontsize=13,
            fontweight="bold",
        )
    plt.tight_layout()
    p3 = output_dir / "source_distribution.png"
    plt.savefig(p3, dpi=300)
    plt.close()
    saved_graphs.append(p3)

    # 4. Duplicate Analysis Summary Chart
    fig, ax = plt.subplots(figsize=(8, 5))
    cat_names = [
        "Train Exact Dups",
        "Valid Exact Dups",
        "Test Exact Dups",
        "Train-Eval Verbatim Leakage",
        "MinHash Near-Dups (J>=0.8)",
    ]
    within_dups = exact_summary.get("within_split_duplicates", {})
    cat_vals = [
        within_dups.get("train", 0),
        within_dups.get("valid", 0),
        within_dups.get("test", 0),
        exact_summary.get("total_verbatim_cross_leakage_count", 0),
        near_summary.get("near_duplicate_pairs_found", 0),
    ]

    colors = ["#34495e", "#34495e", "#34495e", "#c0392b", "#8e44ad"]
    bars = ax.bar(cat_names, cat_vals, color=colors, width=0.55)
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.5, int(yval), ha="center", va="bottom", fontweight="bold")

    ax.set_ylabel("Count", fontsize=11, fontweight="bold")
    ax.set_title("Dataset Duplicates & Cross-Split Leakage Audit", fontsize=13, fontweight="bold")
    plt.xticks(rotation=20, ha="right", fontsize=10)
    plt.tight_layout()
    p4 = output_dir / "duplicate_analysis.png"
    plt.savefig(p4, dpi=300)
    plt.close()
    saved_graphs.append(p4)

    # 5. Topic Distribution Chart (Top 15 Topics)
    fig, ax = plt.subplots(figsize=(10, 6))
    if not top_topics_df.empty:
        sub_top = top_topics_df.head(15).iloc[::-1]
        y_pos = np.arange(len(sub_top))
        height = 0.4

        ax.barh(y_pos - height / 2, sub_top["fake_count"], height, label="Fake (1)", color="#e74c3c", alpha=0.85)
        ax.barh(y_pos + height / 2, sub_top["real_count"], height, label="Real (0)", color="#2ecc71", alpha=0.85)

        ax.set_yticks(y_pos)
        ax.set_yticklabels([t.title() for t in sub_top["topic"]], fontsize=10)
        ax.set_xlabel("Occurrences in Statements", fontsize=11, fontweight="bold")
        ax.set_title("Topic Distribution by Veracity Label (Top 15 Subjects)", fontsize=13, fontweight="bold")
        ax.legend(frameon=True)
    plt.tight_layout()
    p5 = output_dir / "topic_distribution.png"
    plt.savefig(p5, dpi=300)
    plt.close()
    saved_graphs.append(p5)

    # 6. Lexical PMI Shortcut Words Chart
    fig, (ax_f, ax_r) = plt.subplots(1, 2, figsize=(13, 6))
    if not pmi_df.empty:
        top_fake = pmi_df.sort_values(by="pmi_fake", ascending=False).head(12).iloc[::-1]
        top_real = pmi_df.sort_values(by="pmi_real", ascending=False).head(12).iloc[::-1]

        ax_f.barh(top_fake["word"], top_fake["pmi_fake"], color="#e74c3c", alpha=0.85)
        ax_f.set_title("Top Shortcut Words for Fake (PMI)", fontsize=12, fontweight="bold")
        ax_f.set_xlabel("Pointwise Mutual Information (bits)", fontsize=10)

        ax_r.barh(top_real["word"], top_real["pmi_real"], color="#2ecc71", alpha=0.85)
        ax_r.set_title("Top Shortcut Words for Real (PMI)", fontsize=12, fontweight="bold")
        ax_r.set_xlabel("Pointwise Mutual Information (bits)", fontsize=10)

    fig.suptitle("Lexical Shortcut Probe: Words Highly Associated with Veracity Labels", fontsize=14, fontweight="bold")
    plt.tight_layout()
    p6 = output_dir / "most_label_associated_words.png"
    plt.savefig(p6, dpi=300)
    plt.close()
    saved_graphs.append(p6)

    return saved_graphs


# -----------------------------------------------------------------------------
# 10. Markdown Summary Report Generation
# -----------------------------------------------------------------------------
def compile_summary_report(
    size_stats: Dict[str, Any],
    exact_summary: Dict[str, Any],
    near_summary: Dict[str, Any],
    class_metrics: Dict[str, Any],
    source_stats: Dict[str, Any],
    dependence_stats: Dict[str, Any],
    topic_summary: Dict[str, Any],
    pmi_summary: Dict[str, Any],
    output_path: Path,
) -> None:
    """Writes an executive scientific audit report to results/audit/audit_summary_report.md."""
    report_content = f"""# Dataset Quality and Bias Audit Report (LIAR Benchmark)

**Generated:** Automated Audit Module  
**Random Seed:** {DEFAULT_RANDOM_SEED} (Reproducible Deterministic Execution)  

---

## 1. Executive Summary

This report presents a thorough quality, bias, and shortcut vulnerability audit of the LIAR fake news benchmark dataset (Wang, ACL 2017). The audit evaluates feature completeness, duplicate redundancies, label balance, source concentration, label-source statistical dependence, topic divergence, and lexical shortcuts to ensure that downstream evaluations in the **Robustness Framework** are scientifically sound.

---

## 2. Dataset Size and Metadata Completeness

- **Total Records:** {size_stats.get('total_records', 0)}
- **Splits:**
"""
    for s, st in size_stats.get("splits", {}).items():
        report_content += f"  - `{s.upper()}`: {st['records']} rows, {st['columns']} columns ({st['memory_kb']} KB)\n"

    report_content += f"""
### Metadata Integrity Distinction:
- **Missing in Existing Features:** Features such as `speaker_job` and `state_info` contain missing values where PolitiFact had no registered role for the speaker. These are safely populated with `"unknown"`.
- **Systematically Unavailable Metadata:** The raw LIAR benchmark TSV **does not contain publication timestamps**. In compliance with scientific integrity rules, timestamps are recorded as `None` rather than fabricated.

---

## 3. Duplicate and Cross-Split Leakage Audit

- **Exact Duplicate Statements Within Splits:**
  - Train: {exact_summary.get('within_split_duplicates', {}).get('train', 0)}
  - Valid: {exact_summary.get('within_split_duplicates', {}).get('valid', 0)}
  - Test: {exact_summary.get('within_split_duplicates', {}).get('test', 0)}
- **Verbatim Cross-Split Leakage (Train vs Valid/Test):** {exact_summary.get('total_verbatim_cross_leakage_count', 0)}
- **Near-Duplicate Statements (MinHash/LSH, Jaccard $\\ge 0.8$):** {near_summary.get('near_duplicate_pairs_found', 0)} pairs identified in the training corpus.

> [!WARNING]
> Verbatim or near-duplicate statements shared between the training set and evaluation sets artificially inflate model test accuracy. These have been indexed in `results/audit/exact_duplicates_audit.csv`.

---

## 4. Class Distribution & Imbalance Analysis

"""
    for s, cm in class_metrics.items():
        report_content += (
            f"- **Split `{s.upper()}`:** Fake = {cm['fake_count']} ({cm['fake_pct']}%), "
            f"Real = {cm['real_count']} ({cm['real_pct']}%) | "
            f"Imbalance Ratio = {cm['imbalance_ratio']} | Class Entropy = {cm['class_entropy_bits']} bits\n"
        )

    report_content += f"""
---

## 5. Source Concentration & Entropy Analysis

- **Unique Sources / Speakers:** {source_stats.get('unique_sources', 'N/A')}
- **Shannon Entropy of Sources:** {source_stats.get('shannon_entropy_bits', 'N/A')} bits (Normalized: {source_stats.get('normalized_entropy', 'N/A')})
- **Herfindahl-Hirschman Index (HHI):** {source_stats.get('herfindahl_index_hhi', 'N/A')}
- **Gini Coefficient:** {source_stats.get('gini_coefficient', 'N/A')}

A higher Gini coefficient indicates heavy concentration where a small cluster of prominent public figures accounts for a disproportionate share of all statements.

---

## 6. Label-Source Statistical Dependence

- **Chi-Square Statistic ($\chi^2$):** {dependence_stats.get('chi2_statistic', 'N/A')} (p-value: {dependence_stats.get('p_value', 'N/A')})
- **Cramér's V:** {dependence_stats.get('cramers_v', 'N/A')}
- **Mutual Information $I(S; Y)$:** {dependence_stats.get('mutual_information_bits', 'N/A')} bits
- **Shortcut Vulnerability Level:** **{dependence_stats.get('shortcut_risk', 'N/A')}**

> [!NOTE]
> Significant Cramér's V ($p < 0.05$) indicates that speaker identity alone provides predictive signal for the veracity label. Downstream models must be tested with **Source-Only Classifiers** and **Entity Masking** (Module 5) to verify they do not merely memorize speaker reputations.

---

## 7. Topic Divergence (Jensen-Shannon Divergence)

- **Unique Subject Topics:** {topic_summary.get('unique_topics', 'N/A')}
- **Jensen-Shannon Divergence (Fake vs Real):** {topic_summary.get('jensen_shannon_divergence', 'N/A')}
- **Interpretation:** {topic_summary.get('divergence_interpretation', 'N/A')}

---

## 8. Lexical Shortcuts (Pointwise Mutual Information)

Pointwise Mutual Information (PMI) identifies vocabulary words with an unusually high probability of co-occurring with a particular class label:
$$PMI(w, y) = \log_2 \\frac{{P(w, y)}}{{P(w) P(y)}}$$

- **Top Fake Shortcuts:** {', '.join([x['word'] for x in pmi_summary.get('top_10_fake_shortcut_words', [])])}
- **Top Real Shortcuts:** {', '.join([x['word'] for x in pmi_summary.get('top_10_real_shortcut_words', [])])}

These tokens are saved in `results/audit/lexical_pmi_shortcuts.csv`.

---

## 9. Generated Visualizations

The following charts are saved in `results/graphs/`:
1. `class_distribution.png`: Binary class distribution across train/valid/test splits.
2. `missing_values.png`: Completeness of features and documentation of unavailable metadata.
3. `source_distribution.png`: Frequency distribution of top statement originators.
4. `duplicate_analysis.png`: Breakdown of exact duplicates, near-duplicates, and leakage.
5. `topic_distribution.png`: Comparative topic counts between Fake and Real statements.
6. `most_label_associated_words.png`: Top lexical shortcut tokens by PMI.
"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_content)


# -----------------------------------------------------------------------------
# 11. Pipeline Orchestrator
# -----------------------------------------------------------------------------
def run_quality_audit(
    cleaned_dir: Optional[Path] = None,
    results_dir: Optional[Path] = None,
    graphs_dir: Optional[Path] = None,
) -> None:
    """
    Executes the comprehensive audit on the cleaned LIAR dataset splits.
    """
    fix_seed(DEFAULT_RANDOM_SEED)

    c_dir = Path(cleaned_dir) if cleaned_dir is not None else DATASETS_CLEANED_DIR
    res_dir = Path(results_dir) if results_dir is not None else RESULTS_AUDIT_DIR
    grp_dir = Path(graphs_dir) if graphs_dir is not None else RESULTS_GRAPHS_DIR

    res_dir.mkdir(parents=True, exist_ok=True)
    grp_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 75)
    print(" EXECUTING DATASET QUALITY AND BIAS AUDIT MODULE")
    print("=" * 75)

    # 1. Load cleaned splits
    required_splits = ["train", "valid", "test"]
    splits = {}
    for s in required_splits:
        p = c_dir / f"{s}.csv"
        if not p.exists():
            raise FileNotFoundError(
                f"\n[ERROR] Cleaned dataset split '{s}.csv' not found at:\n"
                f"  {p.resolve()}\n\n"
                "Please run data preprocessing first:\n"
                "  python -m src.preprocessing\n"
            )
        splits[s] = pd.read_csv(p)

    text_col = "cleaned_statement" if "cleaned_statement" in splits["train"].columns else "statement"

    # Step 1: Size and Missingness
    print("[1/8] Analyzing dataset size, memory, and feature completeness...")
    size_stats, missing_df = audit_dataset_size_and_missing(splits)
    missing_df.to_csv(res_dir / "missing_values_audit.csv", index=False)

    # Step 2: Exact Duplicates & Leakage
    print("[2/8] Auditing exact duplicates and cross-split leakage via SHA-256 hashes...")
    leakage_df, exact_summary = audit_exact_duplicates(splits, text_col=text_col)
    leakage_df.to_csv(res_dir / "exact_duplicates_audit.csv", index=False)

    # Step 3: Near-Duplicates via MinHash/LSH
    print("[3/8] Auditing near-duplicates using MinHash and LSH (Jaccard >= 0.8)...")
    near_dups_df, near_summary = audit_near_duplicates(splits, text_col=text_col, threshold=0.8)
    near_dups_df.to_csv(res_dir / "near_duplicates_audit.csv", index=False)

    # Step 4: Class Distribution & Imbalance
    print("[4/8] Calculating class distribution, imbalance ratio, and entropy...")
    class_metrics = audit_class_distribution(splits)

    # Step 5: Source Concentration & Entropy
    print("[5/8] Computing source concentration, Gini coefficient, and Shannon entropy...")
    source_stats = audit_source_concentration(splits["train"], source_col="speaker")
    with open(res_dir / "source_concentration_metrics.json", "w", encoding="utf-8") as f:
        json.dump(source_stats, f, indent=2)

    # Step 6: Label-Source Dependence
    print("[6/8] Testing label-source statistical dependence (Chi-Square & Cramer's V)...")
    dependence_stats = audit_source_label_dependence(splits["train"], source_col="speaker")
    with open(res_dir / "source_label_dependence.json", "w", encoding="utf-8") as f:
        json.dump(dependence_stats, f, indent=2)

    # Step 7: Topic Divergence (Jensen-Shannon)
    print("[7/8] Analyzing topic distributions and Jensen-Shannon Divergence...")
    topic_summary, top_topics_df = audit_topic_distribution(splits["train"], subject_col="subject")
    with open(res_dir / "topic_distribution_jsd.json", "w", encoding="utf-8") as f:
        json.dump(topic_summary, f, indent=2)

    # Step 8: Lexical PMI Shortcuts
    print("[8/8] Computing Pointwise Mutual Information (PMI) for lexical shortcuts...")
    pmi_df, pmi_summary = audit_lexical_pmi_shortcuts(splits["train"], text_col=text_col)
    pmi_df.to_csv(res_dir / "lexical_pmi_shortcuts.csv", index=False)

    # Save consolidated dataset statistics
    consolidated_stats = {
        "size_stats": size_stats,
        "exact_duplicates": exact_summary,
        "near_duplicates": near_summary,
        "class_metrics": class_metrics,
        "source_metrics": source_stats,
        "source_dependence": dependence_stats,
        "topic_metrics": topic_summary,
        "pmi_shortcuts": pmi_summary,
    }
    with open(res_dir / "dataset_statistics.json", "w", encoding="utf-8") as f:
        json.dump(consolidated_stats, f, indent=2)

    # Generate Graphs
    print("\n[+] Generating publication-grade visualization graphs...")
    saved_graphs = generate_audit_visualizations(
        class_metrics,
        missing_df,
        source_stats,
        exact_summary,
        near_summary,
        top_topics_df,
        pmi_df,
        grp_dir,
    )
    for g in saved_graphs:
        print(f"  [✓] Graph saved: {g.name}")

    # Compile Markdown Report
    print("\n[+] Compiling executive audit summary report...")
    report_file = res_dir / "audit_summary_report.md"
    compile_summary_report(
        size_stats,
        exact_summary,
        near_summary,
        class_metrics,
        source_stats,
        dependence_stats,
        topic_summary,
        pmi_summary,
        report_file,
    )
    print(f"  [✓] Report generated: {report_file.name}")

    print("\n" + "=" * 75)
    print(" DATASET QUALITY AND BIAS AUDIT COMPLETED SUCCESSFULLY")
    print(f" Audit results: {res_dir.resolve()}")
    print(f" Visual graphs: {grp_dir.resolve()}")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    run_quality_audit()
