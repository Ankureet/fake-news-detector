import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

train_path = Path("C:/Users/Hp/.gemini/antigravity/scratch/fake_news_robustness/datasets/cleaned/train.csv")
val_path = Path("C:/Users/Hp/.gemini/antigravity/scratch/fake_news_robustness/datasets/cleaned/val.csv")
test_path = Path("C:/Users/Hp/.gemini/antigravity/scratch/fake_news_robustness/datasets/cleaned/test.csv")

dfs = [pd.read_csv(p) for p in [train_path, val_path, test_path] if p.exists()]
df = pd.concat(dfs, ignore_index=True)

# Partition speakers
speaker_counts = df["speaker"].value_counts()
np.random.seed(42)

# Shuffle speakers deterministically
speakers = speaker_counts.index.tolist()
np.random.shuffle(speakers)

total = len(df)
train_target = int(total * 0.70)
val_target = int(total * 0.10)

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

train_mask = df["speaker"].isin(train_spks)
val_mask = df["speaker"].isin(val_spks)
test_mask = df["speaker"].isin(test_spks)

print(f"Train records: {train_mask.sum()} ({train_mask.mean()*100:.1f}%), speakers: {len(train_spks)}")
print(f"Val records:   {val_mask.sum()} ({val_mask.mean()*100:.1f}%), speakers: {len(val_spks)}")
print(f"Test records:  {test_mask.sum()} ({test_mask.mean()*100:.1f}%), speakers: {len(test_spks)}")

# Overlap assertions
assert set(train_spks).isdisjoint(set(val_spks))
assert set(train_spks).isdisjoint(set(test_spks))
assert set(val_spks).isdisjoint(set(test_spks))
print("Zero speaker overlap verified!")
