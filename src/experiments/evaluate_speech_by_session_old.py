import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Load speech features
df = pd.read_csv("data/processed/all_mfcc_features.csv")

# Convert labels to numeric
df["label"] = df["label"].map({"h": 0, "m": 1})

# Extract speaker from file name
df["speaker"] = df["file_name"].str[:3]

# Debug checks
print("Unique speakers:", df["speaker"].nunique())
print("Total rows:", len(df))
print("Unique files:", df["file_name"].nunique())
print(df[["file_name", "speaker"]].drop_duplicates().head(20))

# Features / labels / groups
feature_cols = [f"mfcc_{i}" for i in range(13)]
X = df[feature_cols]
y = df["label"]
groups = df["speaker"]

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

gkf = GroupKFold(n_splits=df["speaker"].nunique())

all_probs = []
all_true = []
all_file_names = []
all_speakers = []

for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups), start=1):
    train_speakers = set(df.iloc[train_idx]["speaker"])
    test_speakers = set(df.iloc[test_idx]["speaker"])
    overlap = train_speakers.intersection(test_speakers)

    print(f"\nFold {fold}")
    print("Train speakers:", len(train_speakers))
    print("Test speakers:", len(test_speakers))
    print("Overlap:", overlap)

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    pipeline.fit(X_train, y_train)
    probs = pipeline.predict_proba(X_test)[:, 1]

    all_probs.extend(probs.tolist())
    all_true.extend(y_test.tolist())
    all_file_names.extend(df.iloc[test_idx]["file_name"].tolist())
    all_speakers.extend(df.iloc[test_idx]["speaker"].tolist())

all_probs = np.array(all_probs)
all_true = np.array(all_true)
all_pred = (all_probs > 0.5).astype(int)

acc = accuracy_score(all_true, all_pred)
prec = precision_score(all_true, all_pred)
rec = recall_score(all_true, all_pred)
f1 = f1_score(all_true, all_pred)
roc = roc_auc_score(all_true, all_probs)
cm = confusion_matrix(all_true, all_pred)

print("\nSpeech Model Results (Speaker Independent):")
print("Accuracy:", acc)
print("Precision:", prec)
print("Recall:", rec)
print("F1:", f1)
print("ROC-AUC:", roc)
print("Confusion Matrix:")
print(cm)

os.makedirs("reports", exist_ok=True)

with open("reports/speech_metrics.txt", "w") as f:
    f.write(f"Accuracy: {acc}\n")
    f.write(f"Precision: {prec}\n")
    f.write(f"Recall: {rec}\n")
    f.write(f"F1: {f1}\n")
    f.write(f"ROC-AUC: {roc}\n")
    f.write(f"Confusion Matrix:\n{cm}\n")

pd.DataFrame({
    "file_name": all_file_names,
    "speaker": all_speakers,
    "true_label": all_true,
    "speech_prob": all_probs
}).to_csv("reports/speech_probs.csv", index=False)

print("Saved to reports/speech_metrics.txt and reports/speech_probs.csv")
