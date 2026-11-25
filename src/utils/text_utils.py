"""
Text Cleaning, Normalization, and Duplicate Detection Utilities.

Provides standardized text normalization, missing value sanitization,
and both exact and near-duplicate detection algorithms.
"""

import html
import re
import unicodedata
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple
import pandas as pd


def normalize_text(
    text: str,
    lowercase: bool = True,
    clean_whitespace: bool = True,
    decode_html: bool = True,
    strip_urls: bool = False,
) -> str:
    """
    Standardizes a text string by cleaning whitespace, unescaping HTML entities,
    normalizing unicode characters, and optionally lowercasing.

    Args:
        text: Raw text string to normalize.
        lowercase: Whether to convert text to lowercase.
        clean_whitespace: Whether to collapse multiple spaces/newlines into a single space.
        decode_html: Whether to decode HTML entities (e.g., &amp; -> &).
        strip_urls: Whether to strip or replace web URLs with empty space.

    Returns:
        Cleaned, normalized string.
    """
    if text is None or pd.isna(text):
        return ""

    text = str(text)

    # 1. Decode HTML entities (&amp;, &quot;, &#39;, etc.)
    if decode_html:
        text = html.unescape(text)

    # 2. Normalize Unicode (e.g. smart quotes, accent marks)
    text = unicodedata.normalize("NFKC", text)

    # 3. Strip URLs if requested
    if strip_urls:
        text = re.sub(r"https?://\S+|www\.\S+", "", text)

    # 4. Standardize apostrophes and quotes
    text = re.sub(r"[‘’`]", "'", text)
    text = re.sub(r"[“”]", '"', text)

    # 5. Clean and collapse excessive whitespace
    if clean_whitespace:
        text = re.sub(r"\s+", " ", text).strip()

    # 6. Lowercase
    if lowercase:
        text = text.lower()

    return text


def sanitize_metadata_field(val: any) -> Optional[str]:
    """
    Cleans metadata fields (speaker, state, party, etc.) by mapping empty strings,
    'nan', 'none', 'unknown' representations to None.

    Args:
        val: Raw metadata value.

    Returns:
        Sanitized string or None if empty/unavailable.
    """
    if val is None or pd.isna(val):
        return None

    cleaned = str(val).strip()
    if cleaned.lower() in {"", "nan", "none", "unknown", "undetermined", "null", "n/a"}:
        return None

    return cleaned


def detect_exact_duplicates(
    df: pd.DataFrame, text_column: str = "text"
) -> Tuple[pd.DataFrame, int]:
    """
    Identifies exact duplicate records based on the given text column.

    Args:
        df: Pandas DataFrame containing dataset records.
        text_column: Name of the text column to evaluate.

    Returns:
        A tuple of:
          - DataFrame containing all duplicate rows (keeping all occurrences).
          - Integer count of redundant rows (count of total duplicates minus first occurrences).
    """
    if text_column not in df.columns:
        raise ValueError(f"Column '{text_column}' not found in DataFrame.")

    duplicate_mask = df.duplicated(subset=[text_column], keep=False)
    duplicate_rows = df[duplicate_mask].sort_values(by=text_column)

    # Number of redundant entries that would be removed if deduplicating
    redundant_count = df.duplicated(subset=[text_column], keep="first").sum()

    return duplicate_rows, int(redundant_count)


def _get_char_ngrams(text: str, n: int = 3) -> Set[str]:
    """Extracts a set of character n-grams from text."""
    text = text.replace(" ", "")
    if len(text) < n:
        return {text}
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    """Calculates Jaccard similarity between two sets."""
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a.intersection(set_b))
    union = len(set_a.union(set_b))
    return float(intersection / union) if union > 0 else 0.0


def detect_near_duplicates(
    df: pd.DataFrame,
    text_column: str = "text",
    id_column: str = "id",
    threshold: float = 0.85,
    n_gram: int = 3,
    max_candidates_to_check: int = 5000,
) -> List[Dict[str, any]]:
    """
    Detects pairs of near-duplicate text records using character n-gram Jaccard similarity.
    Uses an inverted n-gram index and length-filtering for efficient pair discovery.

    Args:
        df: Pandas DataFrame containing dataset records.
        text_column: Column name containing normalized text.
        id_column: Column name containing unique record IDs.
        threshold: Jaccard similarity threshold above which pairs are flagged (0.0 to 1.0).
        n_gram: Size of character n-grams (default: 3).
        max_candidates_to_check: Max records to evaluate to prevent excessive pairwise compute.

    Returns:
        List of dicts representing detected near-duplicate pairs:
        [{"id_1": ..., "id_2": ..., "similarity": ..., "text_1": ..., "text_2": ...}]
    """
    if text_column not in df.columns or id_column not in df.columns:
        raise ValueError(f"Required columns '{text_column}' and '{id_column}' must be in DataFrame.")

    # Drop empty or null text rows
    valid_df = df[df[text_column].notna() & (df[text_column].str.len() > 10)].copy()

    # Limit sample if dataset is massive to maintain high speed
    if len(valid_df) > max_candidates_to_check:
        valid_df = valid_df.head(max_candidates_to_check)

    records = valid_df[[id_column, text_column]].to_dict("records")
    n_records = len(records)

    # Pre-extract n-gram sets
    ngram_sets = [
        _get_char_ngrams(r[text_column], n=n_gram) for r in records
    ]

    near_duplicates = []

    # Inverted index from n-gram to document indices for candidate pruning
    inverted_index: Dict[str, List[int]] = defaultdict(list)
    for idx, ngrams in enumerate(ngram_sets):
        for ng in ngrams:
            inverted_index[ng].append(idx)

    evaluated_pairs: Set[Tuple[int, int]] = set()

    for idx1, ngrams1 in enumerate(ngram_sets):
        # Find candidate documents that share at least one n-gram
        candidate_counts: Dict[int, int] = defaultdict(int)
        for ng in ngrams1:
            for cand_idx in inverted_index[ng]:
                if cand_idx > idx1:  # Ensure unique pair evaluation (idx1 < idx2)
                    candidate_counts[cand_idx] += 1

        len1 = len(ngrams1)
        for cand_idx, shared_count in candidate_counts.items():
            len2 = len(ngram_sets[cand_idx])
            # Theoretical upper bound on Jaccard similarity
            max_possible_jaccard = shared_count / (len1 + len2 - shared_count)
            if max_possible_jaccard < threshold:
                continue

            pair_key = (idx1, cand_idx)
            if pair_key in evaluated_pairs:
                continue
            evaluated_pairs.add(pair_key)

            sim = jaccard_similarity(ngrams1, ngram_sets[cand_idx])
            if sim >= threshold:
                near_duplicates.append(
                    {
                        "id_1": records[idx1][id_column],
                        "id_2": records[cand_idx][id_column],
                        "similarity": round(float(sim), 4),
                        "text_1": records[idx1][text_column],
                        "text_2": records[cand_idx][text_column],
                    }
                )

    return near_duplicates
