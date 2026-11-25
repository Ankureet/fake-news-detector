import pandas as pd
import numpy as np
from pathlib import Path

csv_path = Path("C:/Users/Hp/.gemini/antigravity/scratch/fake_news_robustness/datasets/cleaned/pheme_cleaned.csv")
df = pd.read_csv(csv_path)

# Parse UTC timestamp with explicit format
df["dt_utc"] = pd.to_datetime(df["timestamp"], format="%a %b %d %H:%M:%S %z %Y", utc=True)
df = df.sort_values(by="dt_utc").reset_index(drop=True)

print(f"Total sorted records: {len(df)}")
print("First 5 records by time:")
for idx, r in df.head(5).iterrows():
    print(f"  {r['dt_utc']} | Event: {r['event']} | Label: {r['label']} | Id: {r['id']}")

print("\nLast 5 records by time:")
for idx, r in df.tail(5).iterrows():
    print(f"  {r['dt_utc']} | Event: {r['event']} | Label: {r['label']} | Id: {r['id']}")

# Event sequence in chronological order
print("\nChronological event progression:")
for ev, grp in df.groupby("event", sort=False):
    print(f"  {ev:<20}: {len(grp):>4} records | {grp['dt_utc'].min()} to {grp['dt_utc'].max()}")

# Inspect near-duplicates or exact duplicates
exact_dups = df[df.duplicated(subset=["cleaned_statement"], keep=False)]
print(f"\nTotal records involved in exact duplicate statements: {len(exact_dups)}")
print(f"Unique duplicate statements: {exact_dups['cleaned_statement'].nunique()}")

# Check if exact duplicate statements cross event boundaries or are within same event
for stmt, grp in exact_dups.groupby("cleaned_statement"):
    if grp['event'].nunique() > 1:
        print(f"Cross-event duplicate! Stmt: {stmt[:50]}... Events: {grp['event'].unique()}")

