import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, classification_report

csv_path = "C:/Users/Hp/.gemini/antigravity/scratch/fake_news_robustness/datasets/cleaned/pheme_cleaned.csv"
df = pd.read_csv(csv_path)
df["dt_utc"] = pd.to_datetime(df["timestamp"], format="%a %b %d %H:%M:%S %z %Y", utc=True)
df = df.sort_values(by="dt_utc").reset_index(drop=True)

n = len(df)
train_end = 1194
val_end = 1364

train_df = df.iloc[:train_end]
val_df = df.iloc[train_end:val_end]
test_df = df.iloc[val_end:]

X_train, y_train = train_df["cleaned_statement"].values, train_df["label"].values
X_val, y_val = val_df["cleaned_statement"].values, val_df["label"].values
X_test, y_test = test_df["cleaned_statement"].values, test_df["label"].values

c_grid = [0.01, 0.1, 1.0, 10.0, 100.0]
best_f1 = -1.0
best_c = None
best_model = None

print("Tuning C on Validation split:")
for c in c_grid:
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, norm="l2")),
        ("clf", LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=42, solver="lbfgs"))
    ])
    pipe.fit(X_train, y_train)
    val_preds = pipe.predict(X_val)
    f1 = f1_score(y_val, val_preds, average="macro")
    acc = accuracy_score(y_val, val_preds)
    print(f"  C={c:<6} | Val Macro-F1: {f1:.4f} | Val Acc: {acc:.4f}")
    if f1 > best_f1:
        best_f1 = f1
        best_c = c
        best_model = pipe

print(f"\nSelected Best C = {best_c} (Val Macro-F1 = {best_f1:.4f})")

test_preds = best_model.predict(X_test)
test_f1 = f1_score(y_test, test_preds, average="macro")
test_acc = accuracy_score(y_test, test_preds)
test_prec = precision_score(y_test, test_preds, average="macro")
test_rec = recall_score(y_test, test_preds, average="macro")
cm = confusion_matrix(y_test, test_preds)
tn, fp, fn, tp = cm.ravel()
fpr = fp / (fp + tn)

print("\n--- Test Results ---")
print(f"Macro-F1 (Primary): {test_f1:.4f}")
print(f"Accuracy:           {test_acc:.4f}")
print(f"Macro Precision:    {test_prec:.4f}")
print(f"Macro Recall:       {test_rec:.4f}")
print(f"False Positive Rate:{fpr:.4f}")
print(f"Confusion Matrix:   TN={tn}, FP={fp}, FN={fn}, TP={tp}")
print("\nClassification Report:\n" + classification_report(y_test, test_preds, target_names=["Real (0)", "Fake (1)"]))
