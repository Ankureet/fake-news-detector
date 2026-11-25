import pandas as pd

csv_path = "C:/Users/Hp/.gemini/antigravity/scratch/fake_news_robustness/datasets/cleaned/pheme_cleaned.csv"
df = pd.read_csv(csv_path)
df["dt_utc"] = pd.to_datetime(df["timestamp"], format="%a %b %d %H:%M:%S %z %Y", utc=True)
df = df.sort_values(by="dt_utc").reset_index(drop=True)

n = len(df)
train_end = int(round(n * 0.70))  # 1194
val_end = int(round(n * 0.80))    # 1364

train_df = df.iloc[:train_end]
val_df = df.iloc[train_end:val_end]
test_df = df.iloc[val_end:]

print(f"Total: {n}")
print(f"Train: {len(train_df)} ({len(train_df)/n*100:.2f}%) | Real: {(train_df['label']==0).sum()}, Fake: {(train_df['label']==1).sum()} ({ (train_df['label']==1).mean()*100:.1f}% fake)")
print(f"  Time: {train_df['dt_utc'].min()} to {train_df['dt_utc'].max()}")
print(f"  Events: {train_df['event'].value_counts().to_dict()}")

print(f"\nVal:   {len(val_df)} ({len(val_df)/n*100:.2f}%) | Real: {(val_df['label']==0).sum()}, Fake: {(val_df['label']==1).sum()} ({ (val_df['label']==1).mean()*100:.1f}% fake)")
print(f"  Time: {val_df['dt_utc'].min()} to {val_df['dt_utc'].max()}")
print(f"  Events: {val_df['event'].value_counts().to_dict()}")

print(f"\nTest:  {len(test_df)} ({len(test_df)/n*100:.2f}%) | Real: {(test_df['label']==0).sum()}, Fake: {(test_df['label']==1).sum()} ({ (test_df['label']==1).mean()*100:.1f}% fake)")
print(f"  Time: {test_df['dt_utc'].min()} to {test_df['dt_utc'].max()}")
print(f"  Events: {test_df['event'].value_counts().to_dict()}")

# Check timestamp boundaries
print("\nTimestamp boundary checks:")
print(f"Train max <= Val min: {train_df['dt_utc'].max() <= val_df['dt_utc'].min()} (Train max: {train_df['dt_utc'].max()}, Val min: {val_df['dt_utc'].min()})")
print(f"Val max <= Test min:   {val_df['dt_utc'].max() <= test_df['dt_utc'].min()} (Val max: {val_df['dt_utc'].max()}, Test min: {test_df['dt_utc'].min()})")
