"""
Global Configuration and Directory Management.

Centralizes all project paths, random seeds, canonical schema definitions,
and dataset-specific label mappings to maintain consistency across modules.
"""

from pathlib import Path
from typing import Dict, List

# -----------------------------------------------------------------------------
# Base Directories
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data Directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Alternative/Standard Datasets Directory
DATASETS_DIR = PROJECT_ROOT / "datasets"
DATASETS_RAW_LIAR_DIR = DATASETS_DIR / "raw" / "liar"
DATASETS_PROCESSED_DIR = DATASETS_DIR / "processed"
DATASETS_CLEANED_DIR = DATASETS_DIR / "cleaned"

# Results Directories for Audit, Metrics, Models, and Visualizations
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_AUDIT_DIR = RESULTS_DIR / "audit"
RESULTS_GRAPHS_DIR = RESULTS_DIR / "graphs"
RESULTS_METRICS_DIR = RESULTS_DIR / "metrics"
RESULTS_MODELS_DIR = RESULTS_DIR / "models"
RESULTS_SPLITS_DIR = RESULTS_DIR / "splits"

# Specific Dataset Directories
LIAR_RAW_DIR = RAW_DATA_DIR / "liar"
FAKENEWSNET_RAW_DIR = RAW_DATA_DIR / "fakenewsnet"
PHEME_RAW_DIR = RAW_DATA_DIR / "pheme"

LIAR_PROCESSED_DIR = PROCESSED_DATA_DIR / "liar"
FAKENEWSNET_PROCESSED_DIR = PROCESSED_DATA_DIR / "fakenewsnet"
PHEME_PROCESSED_DIR = PROCESSED_DATA_DIR / "pheme"

# Output Directories
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
TABLES_DIR = OUTPUTS_DIR / "tables"
FIGURES_DIR = OUTPUTS_DIR / "figures"
SPLITS_DIR = OUTPUTS_DIR / "splits"
LOGS_DIR = OUTPUTS_DIR / "logs"

# Ensure all essential directories exist
ALL_DIRS = [
    DATA_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    DATASETS_DIR,
    DATASETS_RAW_LIAR_DIR,
    DATASETS_PROCESSED_DIR,
    DATASETS_CLEANED_DIR,
    RESULTS_DIR,
    RESULTS_AUDIT_DIR,
    RESULTS_GRAPHS_DIR,
    RESULTS_METRICS_DIR,
    RESULTS_MODELS_DIR,
    RESULTS_SPLITS_DIR,
    LIAR_RAW_DIR,
    FAKENEWSNET_RAW_DIR,
    PHEME_RAW_DIR,
    LIAR_PROCESSED_DIR,
    FAKENEWSNET_PROCESSED_DIR,
    PHEME_PROCESSED_DIR,
    OUTPUTS_DIR,
    TABLES_DIR,
    FIGURES_DIR,
    SPLITS_DIR,
    LOGS_DIR,
]

for directory in ALL_DIRS:
    directory.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# Reproducibility
# -----------------------------------------------------------------------------
DEFAULT_RANDOM_SEED: int = 42

# -----------------------------------------------------------------------------
# Canonical Dataset Schema
# Every dataset in this framework is normalized to this standardized column layout.
# -----------------------------------------------------------------------------
CANONICAL_COLUMNS: List[str] = [
    "id",              # Unique record identifier
    "text",            # Normalized textual content
    "raw_text",        # Unaltered original text
    "label",           # Standardized binary label: 1 (Fake), 0 (Real)
    "original_label",  # Original label string from benchmark
    "speaker",         # Speaker/author/originator
    "speaker_job",     # Speaker's job/role
    "state",           # Speaker's state/location
    "party",           # Speaker's party affiliation
    "context",         # Venue, medium, or context of utterance
    "subject",         # Topic/subjects
    "timestamp",       # Publication date/time (None if unavailable in raw dataset)
    "dataset",         # Name of the dataset ("liar", "fakenewsnet", "pheme")
    "split",           # Official split ("train", "valid", "test", or "unassigned")
]

# -----------------------------------------------------------------------------
# LIAR Dataset Specific Settings
# -----------------------------------------------------------------------------
# Raw LIAR TSV files contain 14 tab-separated columns without a header
LIAR_RAW_COLUMNS: List[str] = [
    "id",
    "label",
    "statement",
    "subject",
    "speaker",
    "speaker_job",
    "state_info",
    "party_affiliation",
    "barely_true_counts",
    "false_counts",
    "half_true_counts",
    "mostly_true_counts",
    "pants_on_fire_counts",
    "context",
]

# Standard 6-to-2 Binary Mapping for LIAR (Wang, 2017 standard benchmark)
# Fake (1): pants-fire, false, barely-true
# Real (0): half-true, mostly-true, true
LIAR_LABEL_MAPPING_STANDARD: Dict[str, int] = {
    "pants-fire": 1,
    "false": 1,
    "barely-true": 1,
    "half-true": 0,
    "mostly-true": 0,
    "true": 0,
}

# Optional Extreme Binary Mapping (excludes ambiguous half-true / barely-true)
LIAR_LABEL_MAPPING_EXTREME: Dict[str, int] = {
    "pants-fire": 1,
    "false": 1,
    "mostly-true": 0,
    "true": 0,
}
