import pandas as pd
from pathlib import Path

train_path = Path("C:/Users/Hp/.gemini/antigravity/scratch/fake_news_robustness/datasets/cleaned/train.csv")
val_path = Path("C:/Users/Hp/.gemini/antigravity/scratch/fake_news_robustness/datasets/cleaned/val.csv")
test_path = Path("C:/Users/Hp/.gemini/antigravity/scratch/fake_news_robustness/datasets/cleaned/test.csv")

dfs = []
for p in [train_path, val_path, test_path]:
    if p.exists():
        dfs.append(pd.read_csv(p))

df = pd.concat(dfs, ignore_index=True)
print(f"Total LIAR records: {len(df)}")
print(f"Total unique speakers: {df['speaker'].nunique()}")
print(f"Top 5 speakers:\n{df['speaker'].value_counts().head(5)}")
print(f"Missing speakers: {df['speaker'].isna().sum()}")
