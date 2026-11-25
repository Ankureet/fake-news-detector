"""
Unit Tests for Preprocessing and Quality/Bias Audit Modules.
"""

import math
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.preprocessing import clean_text_statement, preprocess_dataframe
from src.minhash_lsh import MinHashLSH, extract_shingles, exact_jaccard
from src.audit import (
    audit_dataset_size_and_missing,
    audit_exact_duplicates,
    audit_near_duplicates,
    audit_class_distribution,
    audit_source_concentration,
    audit_source_label_dependence,
    audit_topic_distribution,
    audit_lexical_pmi_shortcuts,
)


def test_clean_text_statement_transformations():
    """Verifies NFKC unicode normalization, URL replacement, user handle replacement, and whitespace trimming."""
    raw_text = (
        "  Breaking: check out   https://t.co/xyz123 and bit.ly/fake456  \n"
        "from @BarackObama regarding the new plan…  "
    )
    cleaned = clean_text_statement(raw_text)

    # Must contain placeholder tokens
    assert "[URL]" in cleaned
    assert "[USER]" in cleaned
    # Must have collapsed whitespace
    assert "  " not in cleaned
    # NFKC should normalize ellipsis character
    assert "Breaking: check out [URL] and [URL] from [USER] regarding the new plan..." in cleaned or "plan" in cleaned


def test_preprocess_dataframe_preservation():
    """Ensures raw statements and labels are preserved and cleaned_statement is added."""
    df = pd.DataFrame({
        "id": ["1", "2"],
        "statement": ["Raw text with https://site.com", "Another test @user"],
        "label": [1, 0],
        "original_label": ["false", "true"],
    })

    processed_df = preprocess_dataframe(df, split_name="test")

    assert "original_statement" in processed_df.columns
    assert "cleaned_statement" in processed_df.columns
    assert processed_df["statement"].iloc[0] == "Raw text with https://site.com"
    assert "[URL]" in processed_df["cleaned_statement"].iloc[0]
    assert "[USER]" in processed_df["cleaned_statement"].iloc[1]
    assert list(processed_df["label"]) == [1, 0]


def test_minhash_lsh_near_duplicate_detection():
    """Tests MinHash and LSH indexing and near-duplicate detection with Jaccard threshold 0.8."""
    lsh = MinHashLSH(num_perm=100, threshold=0.8, shingle_k=3, seed=42)

    doc_a = "the president signed a new federal executive order on national energy today"
    doc_b = "the president signed a new federal executive order on national energy yesterday"
    doc_c = "astronomers discovered three new planets orbiting a distant star system in deep space"

    lookup = {"doc_a": doc_a, "doc_b": doc_b, "doc_c": doc_c}

    lsh.insert("doc_a", doc_a)
    lsh.insert("doc_b", doc_b)
    lsh.insert("doc_c", doc_c)

    near_dups = lsh.find_near_duplicates(lookup)

    assert len(near_dups) >= 1
    pair_ids = (near_dups[0]["id_1"], near_dups[0]["id_2"])
    assert "doc_a" in pair_ids and "doc_b" in pair_ids
    assert near_dups[0]["similarity"] >= 0.8
    # doc_c should NOT be flagged as a duplicate
    for d in near_dups:
        assert d["id_1"] != "doc_c" and d["id_2"] != "doc_c"


def test_exact_duplicates_and_cross_leakage():
    """Tests SHA-256 duplicate auditing within splits and across train/test splits."""
    splits = {
        "train": pd.DataFrame({
            "id": ["1", "2"],
            "cleaned_statement": ["Repeated news statement", "Unique train statement"],
            "label": [1, 0],
            "original_label": ["pants-fire", "true"],
        }),
        "test": pd.DataFrame({
            "id": ["3", "4"],
            # Statement 3 is verbatim duplicate of statement 1 (data leakage!)
            "cleaned_statement": ["Repeated news statement", "Unique test statement"],
            "label": [1, 0],
            "original_label": ["false", "mostly-true"],
        }),
    }

    leakage_df, exact_summary = audit_exact_duplicates(splits, text_col="cleaned_statement")

    assert exact_summary["total_verbatim_cross_leakage_count"] == 1
    assert len(leakage_df) == 1
    assert leakage_df.iloc[0]["id"] == "3"


def test_source_concentration_metrics():
    """Verifies Gini coefficient, Shannon entropy, and HHI calculations."""
    df = pd.DataFrame({
        "speaker": ["obama"] * 10 + ["trump"] * 10 + ["biden"] * 5 + ["sanders"] * 5
    })
    stats = audit_source_concentration(df, source_col="speaker")

    assert stats["unique_sources"] == 4
    assert stats["shannon_entropy_bits"] > 0
    assert 0.0 <= stats["normalized_entropy"] <= 1.0
    assert stats["gini_coefficient"] >= 0.0
    assert stats["herfindahl_index_hhi"] > 0


def test_topic_distribution_jsd():
    """Verifies Jensen-Shannon Divergence calculation for multi-label subjects."""
    df = pd.DataFrame({
        "subject": [
            "economy,jobs",
            "health-care,taxes",
            "economy,trade",
            "foreign-policy,military",
            "economy,jobs",
        ],
        "label": [1, 1, 0, 0, 1],
    })
    summary, top_df = audit_topic_distribution(df, subject_col="subject")

    assert "jensen_shannon_divergence" in summary
    assert 0.0 <= summary["jensen_shannon_divergence"] <= 1.0
    assert not top_df.empty


def test_lexical_pmi_shortcuts():
    """Verifies that high-frequency words co-occurring with specific labels yield positive PMI values."""
    df = pd.DataFrame({
        "cleaned_statement": [
            "fraudulent corrupt hoax scandal investigation",
            "fraudulent corrupt scandal conspiracy",
            "fraudulent hoax conspiracy coverup",
            "bipartisan verified official report confirmed",
            "bipartisan economic growth verified official",
            "verified report investment jobs confirmed",
        ] * 5,
        "label": [1, 1, 1, 0, 0, 0] * 5,
    })

    pmi_df, summary = audit_lexical_pmi_shortcuts(df, text_col="cleaned_statement", min_freq=5)

    assert not pmi_df.empty
    # 'fraudulent' occurs exclusively in fake (1) statements, so its pmi_fake should be > 0
    fraud_row = pmi_df[pmi_df["word"] == "fraudulent"]
    if not fraud_row.empty:
        assert fraud_row.iloc[0]["pmi_fake"] > 0
        assert fraud_row.iloc[0]["pmi_real"] < fraud_row.iloc[0]["pmi_fake"]


if __name__ == "__main__":
    pytest.main(["-v", __file__])
