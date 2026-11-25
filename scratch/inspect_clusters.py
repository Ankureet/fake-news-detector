import pandas as pd
import numpy as np
from pathlib import Path

csv_path = Path("C:/Users/Hp/.gemini/antigravity/scratch/fake_news_robustness/datasets/cleaned/pheme_cleaned.csv")
df = pd.read_csv(csv_path)
df["dt_utc"] = pd.to_datetime(df["timestamp"], format="%a %b %d %H:%M:%S %z %Y", utc=True)
df = df.sort_values(by="dt_utc").reset_index(drop=True)

# Check near duplicates using Jaccard on n-grams or tokens
def get_shingles(text, k=3):
    tokens = text.lower().split()
    if len(tokens) < k:
        return set([text.lower()])
    return set([" ".join(tokens[i:i+k]) for i in range(len(tokens)-k+1)])

def compute_clusters(df, threshold=0.8):
    shingles = [get_shingles(s) for s in df["cleaned_statement"]]
    n = len(df)
    parent = list(range(n))
    def find(i):
        if parent[i] == i:
            return i
        parent[i] = find(parent[i])
        return parent[i]
    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    # First union exact duplicates
    exact_map = {}
    for i, s in enumerate(df["cleaned_statement"]):
        if s in exact_map:
            union(i, exact_map[s])
        else:
            exact_map[s] = i

    # Near duplicates
    for i in range(n):
        s_i = shingles[i]
        if not s_i:
            continue
        for j in range(i + 1, min(i + 50, n)):  # Check local temporal neighborhood
            s_j = shingles[j]
            if not s_j:
                continue
            inter = len(s_i.intersection(s_j))
            union_len = len(s_i.union(s_j))
            if union_len > 0 and (inter / union_len) >= threshold:
                union(i, j)

    clusters = {}
    for i in range(n):
        root = find(i)
        clusters.setdefault(root, []).append(i)
    return clusters

clusters = compute_clusters(df)
print(f"Total records: {len(df)}")
print(f"Total clusters (singletons + multi-item): {len(clusters)}")
multi_clusters = {k: v for k, v in clusters.items() if len(v) > 1}
print(f"Multi-item clusters: {len(multi_clusters)}")

# Check if any cluster spans across candidate boundary 1182 (69.3%) vs 1193 (70.0%)
for split_tr in [1182, 1193, 1194]:
    crossing_tr = [v for v in multi_clusters.values() if min(v) < split_tr <= max(v)]
    print(f"Split Train at {split_tr}: {len(crossing_tr)} crossing clusters")

# Check candidate Val-Test boundaries around 80% (1364)
# Events around 1364: charliehebdo is 1182 to 1490 (total 309).
# 1182 + 171 = 1353 (79.35%)
for split_va in [1353, 1364, 1491]:
    crossing_va = [v for v in multi_clusters.values() if min(v) < split_va <= max(v)]
    print(f"Split Val/Test at {split_va}: {len(crossing_va)} crossing clusters")
