"""
Backward-compatible wrapper re-exporting original-source matching & manipulation
detection from src.manipulation_detector.
"""

from src.manipulation_detector import (
    SEMANTIC_OPPOSITE_GROUPS,
    are_semantic_opposites,
    compare_against_original_source,
    detect_manipulation,
    find_and_compare_original_source,
    search_local_trusted_sources,
)

__all__ = [
    "SEMANTIC_OPPOSITE_GROUPS",
    "are_semantic_opposites",
    "compare_against_original_source",
    "detect_manipulation",
    "find_and_compare_original_source",
    "search_local_trusted_sources",
]
