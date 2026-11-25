"""
Locality-Sensitive Hashing (LSH) and MinHash Implementation.

Implements near-duplicate document detection using MinHash signatures and
band-based Locality-Sensitive Hashing (LSH) with Jaccard similarity verification.
"""

import hashlib
from collections import defaultdict
from typing import Dict, List, Set, Tuple
import numpy as np

from src.config import DEFAULT_RANDOM_SEED
from src.utils.seed import get_seed_generator

# Large Mersenne prime for universal hashing (2^31 - 1)
LARGE_PRIME = 2147483647


def extract_shingles(text: str, k: int = 3) -> Set[int]:
    """
    Extracts k-character shingles from normalized text and hashes them to 32-bit integers.

    Args:
        text: Input string.
        k: Shingle length (default: 3 character n-grams).

    Returns:
        Set of hashed 32-bit integer shingle identifiers.
    """
    text = text.strip()
    if len(text) < k:
        # For very short texts, use the text itself as a single shingle
        shingle_hash = int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)
        return {shingle_hash}

    shingles = set()
    for i in range(len(text) - k + 1):
        shingle = text[i : i + k]
        # Hash shingle string to a positive 32-bit integer
        h = int(hashlib.md5(shingle.encode("utf-8")).hexdigest()[:8], 16)
        shingles.add(h)

    return shingles


def exact_jaccard(set_a: Set[int], set_b: Set[int]) -> float:
    """Computes exact Jaccard similarity between two sets."""
    if not set_a or not set_b:
        return 0.0
    intersection_len = len(set_a.intersection(set_b))
    union_len = len(set_a.union(set_b))
    return float(intersection_len / union_len) if union_len > 0 else 0.0


class MinHashLSH:
    """
    MinHash with Locality-Sensitive Hashing (LSH) index.

    Parameters:
        num_perm: Number of MinHash permutations (signatures size).
        threshold: Jaccard similarity threshold for near-duplicate identification.
        shingle_k: Size of character shingles.
        seed: Random seed for hash coefficient reproducibility.
    """

    def __init__(
        self,
        num_perm: int = 100,
        threshold: float = 0.8,
        shingle_k: int = 3,
        seed: int = DEFAULT_RANDOM_SEED,
    ):
        self.num_perm = num_perm
        self.threshold = threshold
        self.shingle_k = shingle_k
        self.seed = seed

        # Determine bands (b) and rows per band (r) such that b * r = num_perm
        # and approximation threshold (1/b)^(1/r) approximates target threshold
        self.b, self.r = self._compute_bands_and_rows(num_perm, threshold)

        # Generate deterministic linear hash coefficients: h_i(x) = (a * x + b) % prime
        rng = get_seed_generator(seed)
        self.a_coeffs = rng.integers(1, LARGE_PRIME, size=num_perm, dtype=np.int64)
        self.b_coeffs = rng.integers(0, LARGE_PRIME, size=num_perm, dtype=np.int64)

        # Storage for indexed documents
        self.doc_ids: List[str] = []
        self.shingle_cache: Dict[str, Set[int]] = {}
        self.signatures: Dict[str, np.ndarray] = {}
        # LSH buckets: dict mapping (band_index, band_hash) to list of doc_ids
        self.buckets: Dict[Tuple[int, int], List[str]] = defaultdict(list)

    @staticmethod
    def _compute_bands_and_rows(num_perm: int, threshold: float) -> Tuple[int, int]:
        """Finds band (b) and row (r) combination minimizing error to threshold."""
        best_b, best_r = 20, 5
        min_diff = float("inf")

        for b in range(1, num_perm + 1):
            if num_perm % b == 0:
                r = num_perm // b
                # Theoretical s-curve inflection point: (1/b)**(1/r)
                approx_thresh = (1.0 / b) ** (1.0 / r)
                diff = abs(approx_thresh - threshold)
                if diff < min_diff:
                    min_diff = diff
                    best_b, best_r = b, r

        return best_b, best_r

    def compute_minhash(self, shingles: Set[int]) -> np.ndarray:
        """Computes the MinHash signature vector for a set of shingles."""
        if not shingles:
            return np.zeros(self.num_perm, dtype=np.int64)

        shingle_arr = np.array(list(shingles), dtype=np.int64)
        # Vectorized signature computation:
        # shape: (num_perm, len(shingles))
        hash_matrix = (
            np.outer(self.a_coeffs, shingle_arr) + self.b_coeffs[:, np.newaxis]
        ) % LARGE_PRIME

        # Minimum hash value across all shingles for each permutation
        signature = np.min(hash_matrix, axis=1)
        return signature

    def insert(self, doc_id: str, text: str) -> None:
        """Indexes a document into MinHash and LSH buckets."""
        shingles = extract_shingles(text, k=self.shingle_k)
        signature = self.compute_minhash(shingles)

        self.doc_ids.append(doc_id)
        self.shingle_cache[doc_id] = shingles
        self.signatures[doc_id] = signature

        # Insert signature into LSH bands
        for band_idx in range(self.b):
            start = band_idx * self.r
            end = start + self.r
            band_slice = signature[start:end]
            band_hash = hash(tuple(band_slice))
            self.buckets[(band_idx, band_hash)].append(doc_id)

    def find_near_duplicates(
        self, text_lookup: Dict[str, str]
    ) -> List[Dict[str, any]]:
        """
        Finds all pairs of documents with exact Jaccard similarity >= threshold.

        Args:
            text_lookup: Mapping from doc_id to text string for reporting.

        Returns:
            List of dicts containing pair details:
            [{"id_1": ..., "id_2": ..., "similarity": ..., "text_1": ..., "text_2": ...}]
        """
        candidate_pairs: Set[Tuple[str, str]] = set()

        # 1. Collect candidate pairs sharing at least one LSH bucket
        for (band_idx, band_hash), bucket_docs in self.buckets.items():
            if len(bucket_docs) > 1:
                for i in range(len(bucket_docs)):
                    for j in range(i + 1, len(bucket_docs)):
                        doc1, doc2 = bucket_docs[i], bucket_docs[j]
                        if doc1 != doc2:
                            pair = (min(doc1, doc2), max(doc1, doc2))
                            candidate_pairs.add(pair)

        # 2. Verify candidate pairs using exact Jaccard similarity
        verified_duplicates = []
        for doc1, doc2 in candidate_pairs:
            set1 = self.shingle_cache.get(doc1, set())
            set2 = self.shingle_cache.get(doc2, set())
            sim = exact_jaccard(set1, set2)

            if sim >= self.threshold:
                verified_duplicates.append(
                    {
                        "id_1": doc1,
                        "id_2": doc2,
                        "similarity": round(float(sim), 4),
                        "text_1": text_lookup.get(doc1, ""),
                        "text_2": text_lookup.get(doc2, ""),
                    }
                )

        # Sort pairs by similarity descending
        verified_duplicates.sort(key=lambda x: x["similarity"], reverse=True)
        return verified_duplicates
