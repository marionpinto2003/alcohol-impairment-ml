#Final gait model evaluation pipeline
#Trains and evaluates a Random Forest model using participant-independent GroupKFold validation 

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_FILE = BASE_DIR / "data" / "processed" / "all_window_features.csv"

df = pd.read_csv(DATA_FILE)

groups = df["pid"]
FEATURE_COLUMNS = [
    "mean_x", "mean_y","mean_z",
    "std_x", "std_y", "std_z",
    "mean_magnitude", "std_magnitude"
 ]
X = df[FEATURE_COLUMNS]
y = df["label"]

gkf = GroupKFold(n_splits=5)

accuracies = []
precisions = []
recalls = []
f1s = []
roc_aucs = []

all_y_true = []
all_y_pred = []
all_y_prob = []

for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups), start=1):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    accuracies.append(accuracy_score(y_test, preds))
    precisions.append(precision_score(y_test, preds, zero_division=0))
    recalls.append(recall_score(y_test, preds, zero_division=0))
    f1s.append(f1_score(y_test, preds, zero_division=0))
    roc_aucs.append(roc_auc_score(y_test, probs))

    all_y_true.extend(y_test)
    all_y_pred.extend(preds)
    all_y_prob.extend(probs)

    print(f"\nFold {fold}")
    print("Accuracy:", accuracy_score(y_test, preds))
    print("Precision:", precision_score(y_test, preds, zero_division=0))
    print("Recall:", recall_score(y_test, preds, zero_division=0))
    print("F1 Score:", f1_score(y_test, preds, zero_division=0))
    print("ROC-AUC:", roc_auc_score(y_test, probs))

print("\n=== Mean Cross-Validation Results ===")
print("Accuracy:", np.mean(accuracies))
print("Precision:", np.mean(precisions))
print("Recall:", np.mean(recalls))
print("F1 Score:", np.mean(f1s))
print("ROC-AUC:", np.mean(roc_aucs))

print("\n=== Overall Confusion Matrix ===")
print(confusion_matrix(all_y_true, all_y_pred))

print("\n=== Overall Classification Report ===")
print(classification_report(all_y_true, all_y_pred, zero_division=0))
