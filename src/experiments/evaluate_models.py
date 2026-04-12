import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import GroupKFold

# Load CLEAN gait features
df = pd.read_csv("data/processed/all_window_features_clean.csv")

FEATURE_COLUMNS = [
    "mean_x",
    "mean_y",
    "mean_z",
    "std_x",
    "std_y",
    "std_z",
    "mean_magnitude",
    "std_magnitude",
]

X = df[FEATURE_COLUMNS]
y = df["label"]
groups = df["pid"]

gkf = GroupKFold(n_splits=5)

all_probs = []
all_true = []

for train_idx, test_idx in gkf.split(X, y, groups):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )

    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]

    all_probs.extend(probs)
    all_true.extend(y_test)

all_probs = np.array(all_probs)
all_true = np.array(all_true)
all_pred = (all_probs > 0.5).astype(int)

acc = accuracy_score(all_true, all_pred)
prec = precision_score(all_true, all_pred, zero_division=0)
rec = recall_score(all_true, all_pred, zero_division=0)
f1 = f1_score(all_true, all_pred, zero_division=0)
roc = roc_auc_score(all_true, all_probs)
cm = confusion_matrix(all_true, all_pred)

print("Clean Gait Random Forest Results:")
print("Accuracy:", acc)
print("Precision:", prec)
print("Recall:", rec)
print("F1:", f1)
print("ROC-AUC:", roc)
print("Confusion Matrix:")
print(cm)

os.makedirs("reports", exist_ok=True)

with open("reports/gait_metrics_clean_rf.txt", "w") as f:
    f.write(f"Accuracy: {acc}\n")
    f.write(f"Precision: {prec}\n")
    f.write(f"Recall: {rec}\n")
    f.write(f"F1: {f1}\n")
    f.write(f"ROC-AUC: {roc}\n")
    f.write(f"Confusion Matrix:\n{cm}\n")

out_df = pd.DataFrame({
    "true_label": all_true,
    "gait_prob": all_probs
})
out_df.to_csv("reports/gait_probs_clean_rf.csv", index=False)

print("Saved to reports/gait_metrics_clean_rf.txt and reports/gait_probs_clean_rf.csv")
