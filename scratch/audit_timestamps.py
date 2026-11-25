import pandas as pd
from pathlib import Path

csv_path = Path("C:/Users/Hp/.gemini/antigravity/scratch/fake_news_robustness/datasets/cleaned/pheme_cleaned.csv")
df = pd.read_csv(csv_path)

print(f"Total records in included dataset: {len(df)}")
print(f"Missing timestamps (isna): {df['timestamp'].isna().sum()}")
print(f"Null or whitespace timestamps: {(df['timestamp'].astype(str).str.strip() == '').sum()}")

# Parse timestamps to UTC
ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
print(f"Failed datetime parsing (coerce nulls): {ts.isna().sum()}")

if ts.isna().sum() == 0:
    print(f"Earliest timestamp (UTC): {ts.min()}")
    print(f"Latest timestamp (UTC):   {ts.max()}")
    df["dt"] = ts
    df_sorted = df.sort_values(by="dt")
    print("\n--- Event time spans ---")
    for ev, grp in df.groupby("event"):
        ev_ts = pd.to_datetime(grp["timestamp"], utc=True)
        print(f"  {ev:<20}: {len(grp):>4} records | {ev_ts.min()} -> {ev_ts.max()}")

    # Check exact duplicates in statements
    dup_exact = df.duplicated(subset=["cleaned_statement"], keep=False).sum()
    print(f"\nExact duplicate statements: {dup_exact}")
