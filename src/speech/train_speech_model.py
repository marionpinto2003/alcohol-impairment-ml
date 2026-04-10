import json
import joblib
import pandas as pd
from pathlib import Path

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# paths
DATA_PATH = Path("/Users/tessapinto/Downloads/alcohol-impairment/data/processed/all_mfcc_features_v2.csv")
MODEL_DIR = Path("/Users/tessapinto/Downloads/alcohol-impairment/models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# load data
df = pd.read_csv(DATA_PATH)

# map labels: h = sober, m = intoxicated
df["label"] = df["label"].map({"h": 0, "m": 1})

# keep all speech feature columns
feature_cols = [
    col for col in df.columns
    if col.startswith("mfcc_") or col.startswith("delta_")
]

X = df[feature_cols]
y = df["label"]
# derive speaker_id from filename
df["speaker_id"] = df["file_name"].str[:3]
groups = df["speaker_id"]

# group-based evaluation
gkf = GroupKFold(n_splits=5)

all_true = []
all_pred = []
fold_accuracies = []

for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups), start=1):
    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    fold_accuracies.append(acc)

    all_true.extend(y_test.tolist())
    all_pred.extend(y_pred.tolist())

    print(f"Fold {fold} accuracy: {acc:.6f}")

print("\nMean accuracy:", sum(fold_accuracies) / len(fold_accuracies))
print("\nConfusion Matrix:\n", confusion_matrix(all_true, all_pred))
print("\nClassification Report:\n", classification_report(all_true, all_pred))

# fit final model on full dataset
final_scaler = StandardScaler()
X_scaled = final_scaler.fit_transform(X)

final_model = LogisticRegression(max_iter=1000)
final_model.fit(X_scaled, y)

# save artifacts
joblib.dump(final_model, MODEL_DIR / "speech_model.joblib")
joblib.dump(final_scaler, MODEL_DIR / "speech_scaler.joblib")

with open(MODEL_DIR / "speech_feature_columns.json", "w") as f:
    json.dump(feature_cols, f)

print("\nSaved:")
print(MODEL_DIR / "speech_model.joblib")
print(MODEL_DIR / "speech_scaler.joblib")
print(MODEL_DIR / "speech_feature_columns.json")
