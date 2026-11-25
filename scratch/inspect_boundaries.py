import pandas as pd
import numpy as np
from pathlib import Path

csv_path = Path("C:/Users/Hp/.gemini/antigravity/scratch/fake_news_robustness/datasets/cleaned/pheme_cleaned.csv")
df = pd.read_csv(csv_path)
df["dt_utc"] = pd.to_datetime(df["timestamp"], format="%a %b %d %H:%M:%S %z %Y", utc=True)
df = df.sort_values(by="dt_utc").reset_index(drop=True)

# Look at records 1175 to 1200
print("--- Records 1178 to 1186 ---")
for i in range(1178, min(1186, len(df))):
    r = df.iloc[i]
    print(f"Index {i:4d} | {r['dt_utc']} | Event: {r['event']} | Stmt: {r['cleaned_statement'][:40]}")

# Look at records around 80% (1705 * 0.8 = 1364)
print("\n--- Records 1360 to 1370 ---")
for i in range(1360, min(1370, len(df))):
    r = df.iloc[i]
    print(f"Index {i:4d} | {r['dt_utc']} | Event: {r['event']} | Stmt: {r['cleaned_statement'][:40]}")

# Check duplicate statements across boundaries
# Let's inspect all duplicate statements and their index spans
exact_dups = df[df.duplicated(subset=["cleaned_statement"], keep=False)]
dup_spans = []
for stmt, grp in exact_dups.groupby("cleaned_statement"):
    min_i, max_i = grp.index.min(), grp.index.max()
    dup_spans.append({
        "statement": stmt,
        "count": len(grp),
        "min_index": min_i,
        "max_index": max_i,
        "span": max_i - min_i,
        "event": grp["event"].iloc[0]
    })
dup_df = pd.DataFrame(dup_spans)
print("\nLargest duplicate index spans:")
print(dup_df.sort_values(by="span", ascending=False).head(10))
