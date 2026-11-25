import pandas as pd
import numpy as np

csv_path = "C:/Users/Hp/.gemini/antigravity/scratch/fake_news_robustness/datasets/cleaned/pheme_cleaned.csv"
df = pd.read_csv(csv_path)
df["dt_utc"] = pd.to_datetime(df["timestamp"], format="%a %b %d %H:%M:%S %z %Y", utc=True)
df = df.sort_values(by="dt_utc").reset_index(drop=True)

# Token 3-grams
def get_shingles(text):
    tokens = [t for t in text.lower().split() if len(t) > 1]
    if len(tokens) < 3:
        return set(tokens)
    return set([" ".join(tokens[i:i+3]) for i in range(len(tokens)-2)])

shingles = [get_shingles(s) for s in df["cleaned_statement"]]
n = len(df)

# All-pairs exact check or high similarity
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

# 1. Exact duplicates on cleaned statement
exact_map = {}
for i, s in enumerate(df["cleaned_statement"]):
    if s in exact_map:
        union(i, exact_map[s])
    else:
        exact_map[s] = i

# 2. Near duplicates: compute Jaccard across all pairs
pairs_checked = 0
high_jaccard_pairs = []
for i in range(n):
    si = shingles[i]
    if not si:
        continue
    for j in range(i + 1, n):
        sj = shingles[j]
        if not sj:
            continue
        # Fast size filter: if sizes differ too much, Jaccard < 0.8
        min_sz = min(len(si), len(sj))
        max_sz = max(len(si), len(sj))
        if min_sz / max_sz < 0.8:
            continue
        inter = len(si.intersection(sj))
        union_sz = len(si) + len(sj) - inter
        if union_sz > 0 and (inter / union_sz) >= 0.8:
            high_jaccard_pairs.append((i, j, inter/union_sz))
            union(i, j)

clusters = {}
for i in range(n):
    r = find(i)
    clusters.setdefault(r, []).append(i)

multi = {k: v for k, v in clusters.items() if len(v) > 1}
print(f"Total multi-item duplicate/near-duplicate clusters: {len(multi)}")
print(f"Total records in multi-item clusters: {sum(len(v) for v in multi.values())}")

# Print span of each multi-item cluster
spans = []
for k, v in multi.items():
    spans.append({
        "cluster_id": k,
        "size": len(v),
        "min_idx": min(v),
        "max_idx": max(v),
        "min_time": df.loc[min(v), "dt_utc"],
        "max_time": df.loc[max(v), "dt_utc"],
        "events": df.loc[v, "event"].unique().tolist()
    })

span_df = pd.DataFrame(spans).sort_values(by="min_idx")
print("\nFirst 10 clusters:")
print(span_df.head(10)[["cluster_id", "size", "min_idx", "max_idx", "events"]])

# Check if any cluster spans across the 70% (1193) or 80% (1364) mark
print("\nChecking boundaries:")
for boundary in [1182, 1193, 1194, 1353, 1364, 1491]:
    crossing = span_df[(span_df["min_idx"] < boundary) & (span_df["max_idx"] >= boundary)]
    print(f"Boundary at {boundary}: {len(crossing)} crossing clusters")
    if len(crossing) > 0:
        print(crossing)
