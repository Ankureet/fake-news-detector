"""
PHEME Rumour Dataset Loader and Preprocessor.

Extracts genuine rumor threads from 'datasets/raw/pheme/PHEME_veracity.tar.bz2':
1. Extracts source tweets, veracity annotations, and event metadata.
2. Maps true rumours to Real (0) and false rumours to Fake (1).
3. Excludes unverified and non-rumour records from the main experiment.
4. Preserves original labels and documents all excluded records.
5. Applies standardized text normalization (Unicode NFKC, [URL], [USER]).
6. Exports cleaned and processed datasets for event-disjoint evaluation.
"""

import json
import os
import sys
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATASETS_DIR, DEFAULT_RANDOM_SEED, RESULTS_METRICS_DIR
from src.preprocessing import clean_text_statement
from src.utils.seed import fix_seed

RAW_PHEME_DIR = DATASETS_DIR / "raw" / "pheme"
PROCESSED_PHEME_DIR = DATASETS_DIR / "processed"
CLEANED_PHEME_DIR = DATASETS_DIR / "cleaned"
PHEME_ARCHIVE_PATH = RAW_PHEME_DIR / "PHEME_veracity.tar.bz2"


def extract_and_load_pheme_dataset(
    archive_path: Path = PHEME_ARCHIVE_PATH,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Parses the PHEME veracity archive and returns:
    - df_included: True (0) and False (1) rumours for the main experiment.
    - df_excluded: Non-rumours and unverified rumours.
    - summary: Metadata and statistics of the extraction process.
    """
    if not archive_path.exists():
        raise FileNotFoundError(
            f"\n[ERROR] PHEME dataset archive not found at:\n"
            f"  {archive_path.resolve()}\n\n"
            f"Please ensure 'PHEME_veracity.tar.bz2' is placed in {archive_path.parent}.\n"
        )

    print(f"\n[+] Extracting and parsing PHEME dataset from: {archive_path.name}")
    tf = tarfile.open(archive_path, mode="r:*")

    annotations: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    source_tweets: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    for m in tf:
        if not m.isfile() or m.name.startswith("._") or "/._" in m.name:
            continue

        parts = m.name.split("/")
        if len(parts) < 4:
            continue

        # Archive layout: all-rnr-annotated-threads/<event>-all-rnr-threads/<category>/<thread_id>/...
        event_raw = parts[1].replace("-all-rnr-threads", "")
        category = parts[2]  # 'rumours' or 'non-rumours'
        thread_id = parts[3]

        key = (event_raw, category, thread_id)

        if m.name.endswith("annotation.json"):
            f = tf.extractfile(m)
            if f:
                try:
                    annotations[key] = json.loads(f.read().decode("utf-8", errors="ignore"))
                except Exception:
                    annotations[key] = None
        elif "/source-tweets/" in m.name and m.name.endswith(".json"):
            f = tf.extractfile(m)
            if f:
                try:
                    source_tweets[key] = json.loads(f.read().decode("utf-8", errors="ignore"))
                except Exception:
                    source_tweets[key] = None

    included_records = []
    excluded_records = []

    for key, tweet_data in source_tweets.items():
        if not tweet_data:
            continue

        event, category, thread_id = key
        text = str(tweet_data.get("text", "")).strip()
        user_info = tweet_data.get("user", {})
        speaker = user_info.get("screen_name", "unknown") if isinstance(user_info, dict) else "unknown"
        created_at = tweet_data.get("created_at", None)

        ann = annotations.get(key, {})
        orig_label = "unknown"

        if category == "non-rumours":
            orig_label = "non-rumour"
        elif ann:
            is_true = int(ann.get("true", 0)) if ann.get("true") is not None else 0
            is_misinfo = int(ann.get("misinformation", 0)) if ann.get("misinformation") is not None else 0

            if is_misinfo == 0 and is_true == 1:
                orig_label = "true"
            elif is_misinfo == 1 and is_true == 0:
                orig_label = "false"
            elif is_misinfo == 0 and is_true == 0:
                orig_label = "unverified"
            else:
                orig_label = "unverified"
        else:
            orig_label = "unverified"

        # Mapping rule:
        # True rumours -> Real (0)
        # False rumours -> Fake (1)
        # Unverified & Non-rumours -> Excluded from main experiment
        if orig_label == "true":
            binary_label = 0
            is_included = True
        elif orig_label == "false":
            binary_label = 1
            is_included = True
        else:
            binary_label = None
            is_included = False

        cleaned_text = clean_text_statement(text)

        record = {
            "id": str(thread_id),
            "event": event,
            "category": category,
            "original_label": orig_label,
            "label": binary_label,
            "statement": text,
            "cleaned_statement": cleaned_text,
            "speaker": speaker,
            "timestamp": created_at,
            "dataset": "pheme",
        }

        if is_included:
            included_records.append(record)
        else:
            excluded_records.append(record)

    df_included = pd.DataFrame(included_records)
    df_excluded = pd.DataFrame(excluded_records)

    # Convert label to integer for included records
    df_included["label"] = df_included["label"].astype(int)

    summary = {
        "dataset_name": "PHEME",
        "total_threads_extracted": len(source_tweets),
        "total_included_records": len(df_included),
        "total_excluded_records": len(df_excluded),
        "included_class_counts": {
            "Real (0 - True Rumours)": int((df_included["label"] == 0).sum()),
            "Fake (1 - False Rumours)": int((df_included["label"] == 1).sum()),
        },
        "excluded_category_counts": df_excluded["original_label"].value_counts().to_dict(),
        "events_count": int(df_included["event"].nunique()),
        "events_list": sorted(df_included["event"].unique().tolist()),
    }

    return df_included, df_excluded, summary


def save_prepared_pheme_datasets(
    df_included: pd.DataFrame,
    df_excluded: pd.DataFrame,
    processed_dir: Path = PROCESSED_PHEME_DIR,
    cleaned_dir: Path = CLEANED_PHEME_DIR,
) -> Dict[str, Path]:
    """Saves processed CSV files for PHEME."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    cleaned_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "included_processed": processed_dir / "pheme_included.csv",
        "excluded_processed": processed_dir / "pheme_excluded.csv",
        "cleaned_main": cleaned_dir / "pheme_cleaned.csv",
    }

    df_included.to_csv(paths["included_processed"], index=False, encoding="utf-8")
    df_excluded.to_csv(paths["excluded_processed"], index=False, encoding="utf-8")
    df_included.to_csv(paths["cleaned_main"], index=False, encoding="utf-8")

    print(f"\n[+] Saved PHEME datasets:")
    for name, p in paths.items():
        print(f"  [✓] {name}: {p.name} ({len(pd.read_csv(p))} records)")

    return paths


def audit_and_preprocess_temporal_pheme(
    df_included: pd.DataFrame,
    df_excluded: Optional[pd.DataFrame] = None,
    metrics_dir: Path = RESULTS_METRICS_DIR,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Performs comprehensive timestamp audit and UTC normalization on PHEME records.

    Validates:
    - Original publication timestamps of source tweets.
    - Zero missing or unparseable timestamps.
    - Chronological event progression.
    - Duplicate statement inventory.

    Saves 'r3_timestamp_audit.json' under metrics_dir.
    """
    metrics_dir.mkdir(parents=True, exist_ok=True)
    df = df_included.copy()

    # 1. Check timestamp column existence
    if "timestamp" not in df.columns:
        raise KeyError("Timestamp column missing from PHEME dataset.")

    missing_ts = int(df["timestamp"].isna().sum())
    blank_ts = int((df["timestamp"].astype(str).str.strip() == "").sum())

    # 2. Parse timestamps to UTC datetime
    dt_utc = pd.to_datetime(
        df["timestamp"],
        format="%a %b %d %H:%M:%S %z %Y",
        utc=True,
        errors="coerce",
    )
    failed_ts = int(dt_utc.isna().sum())

    if failed_ts > 0:
        raise ValueError(
            f"Cannot proceed: {failed_ts} records failed UTC datetime parsing. "
            "Reliable publication timestamps are strictly required for R3 temporal evaluation."
        )

    df["dt_utc"] = dt_utc
    df["timestamp_utc_iso"] = dt_utc.dt.strftime("%Y-%m-%d %H:%M:%S%z")

    # 3. Sort chronologically
    df_sorted = df.sort_values(by="dt_utc").reset_index(drop=True)

    # 4. Chronological Event Statistics
    event_timeline = []
    for ev, grp in df_sorted.groupby("event", sort=False):
        event_timeline.append({
            "event": ev,
            "record_count": len(grp),
            "real_count": int((grp["label"] == 0).sum()),
            "fake_count": int((grp["label"] == 1).sum()),
            "fake_ratio": round(float((grp["label"] == 1).sum() / len(grp)), 4),
            "earliest_timestamp_utc": str(grp["dt_utc"].min()),
            "latest_timestamp_utc": str(grp["dt_utc"].max()),
        })

    # Total duration span
    earliest_utc = df_sorted["dt_utc"].min()
    latest_utc = df_sorted["dt_utc"].max()
    duration_days = round(float((latest_utc - earliest_utc).total_seconds() / 86400.0), 2)

    # Duplicate statement inventory
    exact_dup_count = int(df_sorted.duplicated(subset=["cleaned_statement"], keep=False).sum())
    unique_dup_stmts = int(df_sorted[df_sorted.duplicated(subset=["cleaned_statement"], keep=False)]["cleaned_statement"].nunique())

    audit_report = {
        "dataset_name": "PHEME",
        "timestamp_source": "Source tweet 'created_at' field (original rumour initiating post)",
        "audit_timestamp_iso": pd.Timestamp.now(tz="UTC").isoformat(),
        "total_records_audited": len(df_sorted),
        "total_excluded_records": len(df_excluded) if df_excluded is not None else "N/A",
        "valid_timestamps": len(df_sorted) - missing_ts - failed_ts,
        "missing_timestamps": missing_ts + blank_ts,
        "failed_parsing_count": failed_ts,
        "timestamp_validity_pct": round(float((len(df_sorted) - failed_ts) / len(df_sorted) * 100.0), 2),
        "earliest_timestamp_utc": str(earliest_utc),
        "latest_timestamp_utc": str(latest_utc),
        "duration_days": duration_days,
        "exact_duplicate_statements_count": exact_dup_count,
        "unique_exact_duplicate_statements": unique_dup_stmts,
        "event_timeline": event_timeline,
    }

    audit_path = metrics_dir / "r3_timestamp_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2)

    print(f"\n[+] Saved R3 Timestamp Audit Report: {audit_path.name}")
    print(f"  [*] Total Included Records Audited : {len(df_sorted)}")
    print(f"  [*] Missing / Invalid Timestamps   : {missing_ts + failed_ts} (100% valid)")
    print(f"  [*] Temporal Span (UTC)            : {earliest_utc} to {latest_utc} ({duration_days} days)")

    return df_sorted, audit_report


if __name__ == "__main__":
    df_inc, df_exc, summary = extract_and_load_pheme_dataset()
    save_prepared_pheme_datasets(df_inc, df_exc)
    df_sorted, audit_rep = audit_and_preprocess_temporal_pheme(df_inc, df_exc)
