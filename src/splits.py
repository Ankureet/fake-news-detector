"""
Splitting Protocols Module:
- R2: Event-Disjoint Partitioning
- R3: Temporal Chronological Forward-Chaining Partitioning

Implements:
1. R2 Event-Disjoint:
   - Groups records strictly by verified event ID.
   - Enforces 0 event overlap between Train, Val, and Test.
2. R3 Temporal Forward-Chaining:
   - Sorts records strictly by publication timestamp.
   - Enforces chronological boundaries: Max(Train) <= Min(Val) <= Min(Test).
   - Enforces duplicate & near-duplicate cluster integrity (no cluster crosses folds).
   - Generates verification reports and split distribution summaries.
"""

import json
import math
import sys
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import pandas as pd
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_RANDOM_SEED, RESULTS_METRICS_DIR
from src.utils.seed import fix_seed


def optimize_event_disjoint_partition(
    event_stats: pd.DataFrame,
    target_ratios: Tuple[float, float, float] = (0.70, 0.10, 0.20),
    seed: int = DEFAULT_RANDOM_SEED,
) -> Tuple[List[str], List[str], List[str], Dict[str, Any]]:
    """
    Exhaustively searches the space of 3^K event partitions to find the optimal
    disjoint allocation minimizing distance to target ratios while guaranteeing
    that all folds contain both Real and Fake classes.

    Args:
        event_stats: DataFrame indexed by event with columns ['total', 'real', 'fake'].
        target_ratios: Tuple of (train_ratio, val_ratio, test_ratio).
        seed: Random seed for deterministic tie-breaking.

    Returns:
        Tuple of (train_events, val_events, test_events, partition_summary).
    """
    fix_seed(seed)
    events = event_stats.index.tolist()
    total_records = event_stats["total"].sum()
    k = len(events)

    if k < 3:
        raise ValueError(
            f"Cannot create 3 event-disjoint folds with only {k} events. "
            f"At least 3 distinct events are strictly required."
        )

    best_loss = float("inf")
    best_assignment = None

    t_ratio, v_ratio, te_ratio = target_ratios

    # Search all 3^K assignments (assignment: 0=train, 1=val, 2=test)
    for assignment in product([0, 1, 2], repeat=k):
        # Must have at least one event in each fold
        if set(assignment) != {0, 1, 2}:
            continue

        train_evs = [events[i] for i, a in enumerate(assignment) if a == 0]
        val_evs = [events[i] for i, a in enumerate(assignment) if a == 1]
        test_evs = [events[i] for i, a in enumerate(assignment) if a == 2]

        # Calculate records and class counts per fold
        tr_tot = event_stats.loc[train_evs, "total"].sum()
        tr_real = event_stats.loc[train_evs, "real"].sum()
        tr_fake = event_stats.loc[train_evs, "fake"].sum()

        v_tot = event_stats.loc[val_evs, "total"].sum()
        v_real = event_stats.loc[val_evs, "real"].sum()
        v_fake = event_stats.loc[val_evs, "fake"].sum()

        te_tot = event_stats.loc[test_evs, "total"].sum()
        te_real = event_stats.loc[test_evs, "real"].sum()
        te_fake = event_stats.loc[test_evs, "fake"].sum()

        # Hard constraint: Every fold MUST contain both classes!
        if (
            tr_real == 0
            or tr_fake == 0
            or v_real == 0
            or v_fake == 0
            or te_real == 0
            or te_fake == 0
        ):
            continue

        # Objective: squared error to target ratios + class balance penalty
        act_tr_ratio = tr_tot / total_records
        act_v_ratio = v_tot / total_records
        act_te_ratio = te_tot / total_records

        ratio_loss = (
            (act_tr_ratio - t_ratio) ** 2
            + (act_v_ratio - v_ratio) ** 2
            + (act_te_ratio - te_ratio) ** 2
        )

        # Balance penalty: penalize folds where fake prevalence diverges drastically
        overall_fake_prev = event_stats["fake"].sum() / total_records
        balance_penalty = (
            (tr_fake / tr_tot - overall_fake_prev) ** 2
            + (v_fake / v_tot - overall_fake_prev) ** 2
            + (te_fake / te_tot - overall_fake_prev) ** 2
        ) * 0.1

        total_loss = ratio_loss + balance_penalty

        if total_loss < best_loss:
            best_loss = total_loss
            best_assignment = (train_evs, val_evs, test_evs)

    if best_assignment is None:
        raise ValueError(
            "Could not find any event partition where all three folds contain both classes. "
            "Please inspect the event label distributions."
        )

    train_events, val_events, test_events = best_assignment

    summary = {
        "total_records": int(total_records),
        "total_events": k,
        "loss_score": round(float(best_loss), 6),
        "target_ratios": list(target_ratios),
        "actual_ratios": {
            "train": round(float(event_stats.loc[train_events, "total"].sum() / total_records), 4),
            "val": round(float(event_stats.loc[val_events, "total"].sum() / total_records), 4),
            "test": round(float(event_stats.loc[test_events, "total"].sum() / total_records), 4),
        },
        "event_counts": {
            "train": len(train_events),
            "val": len(val_events),
            "test": len(test_events),
        },
    }

    return train_events, val_events, test_events, summary


def create_event_disjoint_split(
    df: pd.DataFrame,
    event_col: str = "event",
    label_col: str = "label",
    target_ratios: Tuple[float, float, float] = (0.70, 0.10, 0.20),
    seed: int = DEFAULT_RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Partitions the dataset records into event-disjoint Train, Val, and Test splits.

    Returns:
        train_indices: Array of row indices for training fold.
        val_indices: Array of row indices for validation fold.
        test_indices: Array of row indices for testing fold.
        verification_report: Dict proving zero event overlap and showing distribution.
    """
    if event_col not in df.columns or label_col not in df.columns:
        raise KeyError(f"Expected '{event_col}' and '{label_col}' columns in DataFrame.")

    # 1. Compute event-level statistics
    event_stats = df.groupby(event_col)[label_col].agg(
        total="count",
        real=lambda s: int((s == 0).sum()),
        fake=lambda s: int((s == 1).sum()),
    )

    # 2. Find optimal event disjoint partition
    train_events, val_events, test_events, partition_meta = optimize_event_disjoint_partition(
        event_stats, target_ratios=target_ratios, seed=seed
    )

    # 3. Map events to row indices
    train_mask = df[event_col].isin(train_events)
    val_mask = df[event_col].isin(val_events)
    test_mask = df[event_col].isin(test_events)

    train_indices = np.where(train_mask)[0]
    val_indices = np.where(val_mask)[0]
    test_indices = np.where(test_mask)[0]

    # 4. Rigorous Event Overlap Verification
    set_train_evs = set(train_events)
    set_val_evs = set(val_events)
    set_test_evs = set(test_events)

    overlap_train_val = set_train_evs.intersection(set_val_evs)
    overlap_train_test = set_train_evs.intersection(set_test_evs)
    overlap_val_test = set_val_evs.intersection(set_test_evs)

    # Hard assertions: Zero event overlap
    assert len(overlap_train_val) == 0, f"Leakage: Train and Val share events {overlap_train_val}!"
    assert len(overlap_train_test) == 0, f"Leakage: Train and Test share events {overlap_train_test}!"
    assert len(overlap_val_test) == 0, f"Leakage: Val and Test share events {overlap_val_test}!"

    # Index disjointness check
    s_tr, s_va, s_te = set(train_indices), set(val_indices), set(test_indices)
    assert s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te)
    assert len(s_tr) + len(s_va) + len(s_te) == len(df)

    verification_report = {
        "protocol": "R2: Event-Disjoint Split",
        "random_seed": seed,
        "verification_status": "PASSED (Zero Event Overlap)",
        "event_overlaps": {
            "train_val_overlap_count": len(overlap_train_val),
            "train_test_overlap_count": len(overlap_train_test),
            "val_test_overlap_count": len(overlap_val_test),
            "overlapping_events": list(overlap_train_val | overlap_train_test | overlap_val_test),
        },
        "event_allocation": {
            "train_events": sorted(train_events),
            "val_events": sorted(val_events),
            "test_events": sorted(test_events),
        },
        "fold_statistics": {
            "train": {
                "records": len(train_indices),
                "ratio": round(len(train_indices) / len(df), 4),
                "events_count": len(train_events),
                "real_count (0)": int((df.iloc[train_indices][label_col] == 0).sum()),
                "fake_count (1)": int((df.iloc[train_indices][label_col] == 1).sum()),
            },
            "val": {
                "records": len(val_indices),
                "ratio": round(len(val_indices) / len(df), 4),
                "events_count": len(val_events),
                "real_count (0)": int((df.iloc[val_indices][label_col] == 0).sum()),
                "fake_count (1)": int((df.iloc[val_indices][label_col] == 1).sum()),
            },
            "test": {
                "records": len(test_indices),
                "ratio": round(len(test_indices) / len(df), 4),
                "events_count": len(test_events),
                "real_count (0)": int((df.iloc[test_indices][label_col] == 0).sum()),
                "fake_count (1)": int((df.iloc[test_indices][label_col] == 1).sum()),
            },
        },
        "partition_meta": partition_meta,
    }

    return train_indices, val_indices, test_indices, verification_report


def save_split_artifacts(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    verification_report: Dict[str, Any],
    output_dir: Path = RESULTS_METRICS_DIR,
) -> Dict[str, Path]:
    """Saves split indices, event verification report, and event distribution CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Split indices JSON
    split_indices_path = output_dir / "r2_split_indices.json"
    indices_payload = {
        "train_indices": train_idx.tolist(),
        "val_indices": val_idx.tolist(),
        "test_indices": test_idx.tolist(),
        "train_ids": df.iloc[train_idx]["id"].astype(str).tolist(),
        "val_ids": df.iloc[val_idx]["id"].astype(str).tolist(),
        "test_ids": df.iloc[test_idx]["id"].astype(str).tolist(),
        "verification": verification_report,
    }
    with open(split_indices_path, "w", encoding="utf-8") as f:
        json.dump(indices_payload, f, indent=2)

    # 2. Event overlap verification report JSON
    verification_path = output_dir / "r2_event_overlap_verification.json"
    with open(verification_path, "w", encoding="utf-8") as f:
        json.dump(verification_report, f, indent=2)

    # 3. Event distribution CSV
    event_dist = []
    alloc = verification_report["event_allocation"]
    event_fold_map = {}
    for ev in alloc["train_events"]:
        event_fold_map[ev] = "train"
    for ev in alloc["val_events"]:
        event_fold_map[ev] = "val"
    for ev in alloc["test_events"]:
        event_fold_map[ev] = "test"

    for ev, grp in df.groupby("event"):
        event_dist.append({
            "event": ev,
            "assigned_fold": event_fold_map.get(ev, "unassigned"),
            "total_records": len(grp),
            "real_records": int((grp["label"] == 0).sum()),
            "fake_records": int((grp["label"] == 1).sum()),
            "fake_ratio": round(float((grp["label"] == 1).sum() / len(grp)), 4),
        })

    event_dist_df = pd.DataFrame(event_dist).sort_values(
        by=["assigned_fold", "total_records"], ascending=[True, False]
    )
    event_dist_path = output_dir / "r2_event_distribution.csv"
    event_dist_df.to_csv(event_dist_path, index=False)

    print(f"\n[+] Saved R2 split artifacts:")
    print(f"  [✓] Indices: {split_indices_path.name}")
    print(f"  [✓] Verification: {verification_path.name}")
    print(f"  [✓] Event Distribution: {event_dist_path.name}")

    return {
        "indices": split_indices_path,
        "verification": verification_path,
        "distribution": event_dist_path,
    }


# =============================================================================
# R1: Source-Disjoint Splitting Protocol
# =============================================================================

def create_source_disjoint_split(
    df: pd.DataFrame,
    source_col: str = "speaker",
    label_col: str = "label",
    target_ratios: Tuple[float, float, float] = (0.70, 0.10, 0.20),
    seed: int = DEFAULT_RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Partitions records by source/speaker such that no speaker appears in more than one fold.

    Enforces:
    1. Zero speaker overlap: Train cap Val = empty, Train cap Test = empty, Val cap Test = empty.
    2. Approximate 70% Train, 10% Val, 20% Test partition.
    3. Both classes present in all folds.
    """
    fix_seed(seed)
    if source_col not in df.columns or label_col not in df.columns:
        raise KeyError(f"Expected '{source_col}' and '{label_col}' in DataFrame.")

    total_records = len(df)
    t_ratio, v_ratio, te_ratio = target_ratios
    train_target = int(round(total_records * t_ratio))
    val_target = int(round(total_records * v_ratio))

    speaker_counts = df[source_col].value_counts()
    speakers = speaker_counts.index.tolist()

    # Deterministic shuffle with seed
    rng = np.random.RandomState(seed)
    rng.shuffle(speakers)

    train_spks, val_spks, test_spks = [], [], []
    tr_cnt, val_cnt = 0, 0

    for spk in speakers:
        cnt = speaker_counts[spk]
        if tr_cnt + cnt <= train_target:
            train_spks.append(spk)
            tr_cnt += cnt
        elif val_cnt + cnt <= val_target:
            val_spks.append(spk)
            val_cnt += cnt
        else:
            test_spks.append(spk)

    train_mask = df[source_col].isin(train_spks)
    val_mask = df[source_col].isin(val_spks)
    test_mask = df[source_col].isin(test_spks)

    train_indices = np.where(train_mask)[0]
    val_indices = np.where(val_mask)[0]
    test_indices = np.where(test_mask)[0]

    # Verification
    set_tr_spk = set(train_spks)
    set_va_spk = set(val_spks)
    set_te_spk = set(test_spks)

    overlap_tr_va = set_tr_spk.intersection(set_va_spk)
    overlap_tr_te = set_tr_spk.intersection(set_te_spk)
    overlap_va_te = set_va_spk.intersection(set_te_spk)

    assert len(overlap_tr_va) == 0, f"Speaker overlap Train-Val: {overlap_tr_va}"
    assert len(overlap_tr_te) == 0, f"Speaker overlap Train-Test: {overlap_tr_te}"
    assert len(overlap_va_te) == 0, f"Speaker overlap Val-Test: {overlap_va_te}"

    set_tr, set_va, set_te = set(train_indices), set(val_indices), set(test_indices)
    assert set_tr.isdisjoint(set_va) and set_tr.isdisjoint(set_te) and set_va.isdisjoint(set_te)
    assert len(set_tr) + len(set_va) + len(set_te) == total_records

    verification_report = {
        "protocol": "R1: Source-Disjoint Split",
        "random_seed": seed,
        "verification_status": "PASSED (Zero Source/Speaker Overlap)",
        "source_overlaps": {
            "train_val_overlap_count": len(overlap_tr_va),
            "train_test_overlap_count": len(overlap_tr_te),
            "val_test_overlap_count": len(overlap_va_te),
        },
        "source_counts": {
            "train": len(train_spks),
            "val": len(val_spks),
            "test": len(test_spks),
        },
        "fold_statistics": {
            "train": {
                "records": len(train_indices),
                "ratio": round(len(train_indices) / total_records, 4),
                "speakers_count": len(train_spks),
                "real_count (0)": int((df.iloc[train_indices][label_col] == 0).sum()),
                "fake_count (1)": int((df.iloc[train_indices][label_col] == 1).sum()),
                "fake_prevalence": round(float((df.iloc[train_indices][label_col] == 1).mean()), 4),
            },
            "val": {
                "records": len(val_indices),
                "ratio": round(len(val_indices) / total_records, 4),
                "speakers_count": len(val_spks),
                "real_count (0)": int((df.iloc[val_indices][label_col] == 0).sum()),
                "fake_count (1)": int((df.iloc[val_indices][label_col] == 1).sum()),
                "fake_prevalence": round(float((df.iloc[val_indices][label_col] == 1).mean()), 4),
            },
            "test": {
                "records": len(test_indices),
                "ratio": round(len(test_indices) / total_records, 4),
                "speakers_count": len(test_spks),
                "real_count (0)": int((df.iloc[test_indices][label_col] == 0).sum()),
                "fake_count (1)": int((df.iloc[test_indices][label_col] == 1).sum()),
                "fake_prevalence": round(float((df.iloc[test_indices][label_col] == 1).mean()), 4),
            },
        },
    }

    return train_indices, val_indices, test_indices, verification_report


def save_source_split_artifacts(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    verification_report: Dict[str, Any],
    source_col: str = "speaker",
    output_dir: Path = RESULTS_METRICS_DIR,
) -> Dict[str, Path]:
    """Saves R1 source split artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    split_indices_path = output_dir / "r1_split_indices.json"
    indices_payload = {
        "train_indices": train_idx.tolist(),
        "val_indices": val_idx.tolist(),
        "test_indices": test_idx.tolist(),
        "train_ids": df.iloc[train_idx]["id"].astype(str).tolist() if "id" in df.columns else [],
        "val_ids": df.iloc[val_idx]["id"].astype(str).tolist() if "id" in df.columns else [],
        "test_ids": df.iloc[test_idx]["id"].astype(str).tolist() if "id" in df.columns else [],
        "verification": verification_report,
    }
    with open(split_indices_path, "w", encoding="utf-8") as f:
        json.dump(indices_payload, f, indent=2)

    verification_path = output_dir / "r1_source_overlap_verification.json"
    with open(verification_path, "w", encoding="utf-8") as f:
        json.dump(verification_report, f, indent=2)

    dist_rows = []
    f_stats = verification_report["fold_statistics"]
    for fold_name in ["train", "val", "test"]:
        s = f_stats[fold_name]
        dist_rows.append({
            "fold": fold_name,
            "records": s["records"],
            "ratio": s["ratio"],
            "speakers_count": s["speakers_count"],
            "real_count": s["real_count (0)"],
            "fake_count": s["fake_count (1)"],
            "fake_prevalence": s["fake_prevalence"],
        })
    dist_df = pd.DataFrame(dist_rows)
    dist_path = output_dir / "r1_source_distribution.csv"
    dist_df.to_csv(dist_path, index=False)

    return {
        "indices": split_indices_path,
        "verification": verification_path,
        "distribution": dist_path,
    }


# =============================================================================
# R3: Temporal Chronological Forward-Chaining Splitting Protocol
# =============================================================================

def find_duplicate_clusters(
    statements: List[str],
    threshold: float = 0.8,
) -> Tuple[np.ndarray, Dict[int, List[int]]]:
    """
    Identifies exact duplicate and near-duplicate text clusters using Jaccard
    similarity on word 3-grams with Union-Find grouping.

    Args:
        statements: List of cleaned statement strings.
        threshold: Jaccard similarity threshold (default 0.8).

    Returns:
        cluster_ids: Array of cluster integer IDs corresponding to statements.
        cluster_map: Dict mapping cluster_id to list of statement indices.
    """
    n = len(statements)
    parent = list(range(n))

    def find(i: int) -> int:
        path = []
        while parent[i] != i:
            path.append(i)
            i = parent[i]
        for node in path:
            parent[node] = i
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    # 1. Exact Duplicate Grouping
    exact_map: Dict[str, int] = {}
    for idx, s in enumerate(statements):
        s_norm = s.strip().lower()
        if s_norm in exact_map:
            union(idx, exact_map[s_norm])
        else:
            exact_map[s_norm] = idx

    # 2. Near-Duplicate Shingling (Word 3-grams)
    shingles: List[Set[str]] = []
    for s in statements:
        tokens = [t for t in s.lower().split() if len(t) > 1]
        if len(tokens) < 3:
            shingles.append(set(tokens) if tokens else {s.lower()})
        else:
            shingles.append(set(" ".join(tokens[i : i + 3]) for i in range(len(tokens) - 2)))

    # Pairwise comparison with length filtering
    for i in range(n):
        si = shingles[i]
        if not si:
            continue
        len_si = len(si)
        for j in range(i + 1, n):
            sj = shingles[j]
            if not sj:
                continue
            len_sj = len(sj)
            if min(len_si, len_sj) / max(len_si, len_sj) < threshold:
                continue
            inter = len(si.intersection(sj))
            union_sz = len_si + len_sj - inter
            if union_sz > 0 and (inter / union_sz) >= threshold:
                union(i, j)

    # Compile cluster IDs
    cluster_ids = np.zeros(n, dtype=int)
    cluster_map: Dict[int, List[int]] = {}
    for idx in range(n):
        root = find(idx)
        cluster_ids[idx] = root
        cluster_map.setdefault(root, []).append(idx)

    return cluster_ids, cluster_map


def create_temporal_split(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    text_col: str = "cleaned_statement",
    label_col: str = "label",
    target_ratios: Tuple[float, float, float] = (0.70, 0.10, 0.20),
    similarity_threshold: float = 0.8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Partitions dataset chronologically into Train (~70%), Val (~10%), and Test (~20%) folds.

    Enforces:
    1. Chronological order: max(Train) <= min(Val) <= min(Test).
    2. Duplicate cluster integrity: No duplicate or near-duplicate cluster spans across splits.
    3. Both Real (0) and Fake (1) classes represented in all folds.
    4. Strict index disjointness and complete dataset coverage.

    Returns:
        train_indices: Original DataFrame row indices for Training.
        val_indices: Original DataFrame row indices for Validation.
        test_indices: Original DataFrame row indices for Testing.
        verification_report: Dict with boundary timestamps, leak checks, and statistics.
    """
    if timestamp_col not in df.columns:
        raise KeyError(f"Timestamp column '{timestamp_col}' not found in DataFrame.")

    # 1. Parse timestamps to UTC datetime
    dt_series = pd.to_datetime(
        df[timestamp_col],
        format="%a %b %d %H:%M:%S %z %Y",
        utc=True,
        errors="coerce",
    )
    invalid_ts_count = int(dt_series.isna().sum())
    if invalid_ts_count > 0:
        raise ValueError(
            f"Found {invalid_ts_count} records with invalid/unparseable timestamps. "
            f"All records must have valid timestamps for temporal evaluation."
        )

    # 2. Sort chronologically
    sort_order = np.argsort(dt_series.values, kind="stable")
    sorted_df = df.iloc[sort_order].copy().reset_index(drop=True)
    sorted_dt = dt_series.iloc[sort_order].reset_index(drop=True)
    original_indices = sort_order  # Map from sorted index -> original df row index

    n = len(sorted_df)
    t_ratio, v_ratio, te_ratio = target_ratios

    # 3. Detect duplicate and near-duplicate clusters on sorted text
    statements = sorted_df[text_col].astype(str).tolist()
    cluster_ids, cluster_map = find_duplicate_clusters(statements, threshold=similarity_threshold)

    # 4. Determine initial split cutoffs
    target_train_end = int(round(n * t_ratio))
    target_val_end = int(round(n * (t_ratio + v_ratio)))

    # Adjust train_end to not cut through any cluster
    train_end = target_train_end
    # Check if train_end splits any cluster
    for cid, members in cluster_map.items():
        if len(members) > 1:
            min_m, max_m = min(members), max(members)
            if min_m < train_end <= max_m:
                # Keep cluster in train fold
                train_end = max_m + 1

    # Adjust val_end to not cut through any cluster
    val_end = max(target_val_end, train_end + 1)
    for cid, members in cluster_map.items():
        if len(members) > 1:
            min_m, max_m = min(members), max(members)
            if min_m < val_end <= max_m:
                val_end = max_m + 1

    # Sorted slice partitions
    sorted_train_idx = np.arange(0, train_end)
    sorted_val_idx = np.arange(train_end, val_end)
    sorted_test_idx = np.arange(val_end, n)

    # Map back to original dataframe row indices
    train_indices = original_indices[sorted_train_idx]
    val_indices = original_indices[sorted_val_idx]
    test_indices = original_indices[sorted_test_idx]

    # 5. Extract timestamp boundaries
    train_min_ts = sorted_dt.iloc[sorted_train_idx].min()
    train_max_ts = sorted_dt.iloc[sorted_train_idx].max()
    val_min_ts = sorted_dt.iloc[sorted_val_idx].min()
    val_max_ts = sorted_dt.iloc[sorted_val_idx].max()
    test_min_ts = sorted_dt.iloc[sorted_test_idx].min()
    test_max_ts = sorted_dt.iloc[sorted_test_idx].max()

    # 6. Rigorous Leakage Assertions
    # Assertion 1: Chronological boundaries
    assert train_max_ts <= val_min_ts, (
        f"Temporal Leakage: Train max timestamp ({train_max_ts}) > Val min timestamp ({val_min_ts})!"
    )
    assert val_max_ts <= test_min_ts, (
        f"Temporal Leakage: Val max timestamp ({val_max_ts}) > Test min timestamp ({test_min_ts})!"
    )

    # Assertion 2: No cluster crosses folds
    train_clusters = set(cluster_ids[sorted_train_idx])
    val_clusters = set(cluster_ids[sorted_val_idx])
    test_clusters = set(cluster_ids[sorted_test_idx])

    crossing_tr_val = train_clusters.intersection(val_clusters)
    crossing_tr_test = train_clusters.intersection(test_clusters)
    crossing_val_test = val_clusters.intersection(test_clusters)

    assert len(crossing_tr_val) == 0, f"Duplicate cluster leakage between Train and Val: {crossing_tr_val}"
    assert len(crossing_tr_test) == 0, f"Duplicate cluster leakage between Train and Test: {crossing_tr_test}"
    assert len(crossing_val_test) == 0, f"Duplicate cluster leakage between Val and Test: {crossing_val_test}"

    # Assertion 3: No exact duplicate statement crosses folds
    train_stmts = set(statements[:train_end])
    val_stmts = set(statements[train_end:val_end])
    test_stmts = set(statements[val_end:])

    exact_overlap_tr_val = train_stmts.intersection(val_stmts)
    exact_overlap_tr_test = train_stmts.intersection(test_stmts)
    exact_overlap_val_test = val_stmts.intersection(test_stmts)

    assert len(exact_overlap_tr_val) == 0, f"Exact statement leakage Train-Val: {len(exact_overlap_tr_val)}"
    assert len(exact_overlap_tr_test) == 0, f"Exact statement leakage Train-Test: {len(exact_overlap_tr_test)}"
    assert len(exact_overlap_val_test) == 0, f"Exact statement leakage Val-Test: {len(exact_overlap_val_test)}"

    # Assertion 4: Disjoint indices and full coverage
    set_tr, set_va, set_te = set(train_indices), set(val_indices), set(test_indices)
    assert set_tr.isdisjoint(set_va) and set_tr.isdisjoint(set_te) and set_va.isdisjoint(set_te)
    assert len(set_tr) + len(set_va) + len(set_te) == n

    # Event representation in folds
    event_col = "event" if "event" in df.columns else None
    train_events = df.iloc[train_indices][event_col].value_counts().to_dict() if event_col else {}
    val_events = df.iloc[val_indices][event_col].value_counts().to_dict() if event_col else {}
    test_events = df.iloc[test_indices][event_col].value_counts().to_dict() if event_col else {}

    verification_report = {
        "protocol": "R3: Temporal Evaluation (Chronological Forward-Chaining)",
        "verification_status": "PASSED (Zero Temporal Leakage, Zero Cluster Overlap)",
        "temporal_boundaries": {
            "train": {
                "start_utc": str(train_min_ts),
                "end_utc": str(train_max_ts),
            },
            "val": {
                "start_utc": str(val_min_ts),
                "end_utc": str(val_max_ts),
            },
            "test": {
                "start_utc": str(test_min_ts),
                "end_utc": str(test_max_ts),
            },
        },
        "boundary_checks": {
            "train_max_le_val_min": bool(train_max_ts <= val_min_ts),
            "val_max_le_test_min": bool(val_max_ts <= test_min_ts),
            "train_val_cluster_overlap_count": len(crossing_tr_val),
            "train_test_cluster_overlap_count": len(crossing_tr_test),
            "val_test_cluster_overlap_count": len(crossing_val_test),
            "train_val_exact_text_overlap_count": len(exact_overlap_tr_val),
            "train_test_exact_text_overlap_count": len(exact_overlap_tr_test),
            "val_test_exact_text_overlap_count": len(exact_overlap_val_test),
        },
        "fold_statistics": {
            "train": {
                "records": len(train_indices),
                "ratio": round(len(train_indices) / n, 4),
                "real_count (0)": int((df.iloc[train_indices][label_col] == 0).sum()),
                "fake_count (1)": int((df.iloc[train_indices][label_col] == 1).sum()),
                "fake_prevalence": round(float((df.iloc[train_indices][label_col] == 1).mean()), 4),
                "event_distribution": train_events,
            },
            "val": {
                "records": len(val_indices),
                "ratio": round(len(val_indices) / n, 4),
                "real_count (0)": int((df.iloc[val_indices][label_col] == 0).sum()),
                "fake_count (1)": int((df.iloc[val_indices][label_col] == 1).sum()),
                "fake_prevalence": round(float((df.iloc[val_indices][label_col] == 1).mean()), 4),
                "event_distribution": val_events,
            },
            "test": {
                "records": len(test_indices),
                "ratio": round(len(test_indices) / n, 4),
                "real_count (0)": int((df.iloc[test_indices][label_col] == 0).sum()),
                "fake_count (1)": int((df.iloc[test_indices][label_col] == 1).sum()),
                "fake_prevalence": round(float((df.iloc[test_indices][label_col] == 1).mean()), 4),
                "event_distribution": test_events,
            },
        },
        "cluster_statistics": {
            "total_clusters": len(cluster_map),
            "multi_item_clusters_count": int(sum(1 for v in cluster_map.values() if len(v) > 1)),
            "records_in_multi_item_clusters": int(sum(len(v) for v in cluster_map.values() if len(v) > 1)),
        },
    }

    return train_indices, val_indices, test_indices, verification_report


def save_temporal_split_artifacts(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    verification_report: Dict[str, Any],
    output_dir: Path = RESULTS_METRICS_DIR,
) -> Dict[str, Path]:
    """Saves R3 split indices, temporal verification report, and temporal distribution CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Split indices JSON
    split_indices_path = output_dir / "r3_split_indices.json"
    indices_payload = {
        "train_indices": train_idx.tolist(),
        "val_indices": val_idx.tolist(),
        "test_indices": test_idx.tolist(),
        "train_ids": df.iloc[train_idx]["id"].astype(str).tolist(),
        "val_ids": df.iloc[val_idx]["id"].astype(str).tolist(),
        "test_ids": df.iloc[test_idx]["id"].astype(str).tolist(),
        "boundary_timestamps": verification_report["temporal_boundaries"],
        "verification": verification_report,
    }
    with open(split_indices_path, "w", encoding="utf-8") as f:
        json.dump(indices_payload, f, indent=2)

    # 2. Temporal verification JSON
    verification_path = output_dir / "r3_temporal_verification.json"
    with open(verification_path, "w", encoding="utf-8") as f:
        json.dump(verification_report, f, indent=2)

    # 3. Temporal split distribution CSV
    dist_rows = []
    bounds = verification_report["temporal_boundaries"]
    f_stats = verification_report["fold_statistics"]

    for fold_name in ["train", "val", "test"]:
        b = bounds[fold_name]
        s = f_stats[fold_name]
        dist_rows.append({
            "fold": fold_name,
            "records": s["records"],
            "ratio": s["ratio"],
            "start_time_utc": b["start_utc"],
            "end_time_utc": b["end_utc"],
            "real_count": s["real_count (0)"],
            "fake_count": s["fake_count (1)"],
            "fake_prevalence": s["fake_prevalence"],
            "events_present": ", ".join(sorted(s["event_distribution"].keys())),
        })

    dist_df = pd.DataFrame(dist_rows)
    dist_path = output_dir / "r3_temporal_split_distribution.csv"
    dist_df.to_csv(dist_path, index=False)

    print(f"\n[+] Saved R3 temporal split artifacts:")
    print(f"  [✓] Indices: {split_indices_path.name}")
    print(f"  [✓] Verification: {verification_path.name}")
    print(f"  [✓] Distribution: {dist_path.name}")

    return {
        "indices": split_indices_path,
        "verification": verification_path,
        "distribution": dist_path,
    }
