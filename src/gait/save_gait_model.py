#Final gait model export pipeline
#Trains model on full dataset and saves for backend inference

import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_score

DATA_PATH = Path("/Users/tessapinto/Downloads/alcohol-impairment/data/processed/all_window_features_clean.csv")
MODELS_DIR = Path("/Users/tessapinto/Downloads/alcohol-impairment/models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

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

LABEL_COLUMN = "label"
GROUP_COLUMN = "pid"

df = pd.read_csv(DATA_PATH)

X = df[FEATURE_COLUMNS]
y = df[LABEL_COLUMN]
groups = df[GROUP_COLUMN]

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

gkf = GroupKFold(n_splits=5)

scores = cross_val_score(
    model,
    X,
    y,
    cv=gkf.split(X, y, groups),
    scoring="accuracy"
)

print("Fold accuracies:", scores)
print("Mean accuracy:", np.mean(scores))

# train final model on full dataset after CV
model.fit(X, y)

joblib.dump(model, MODELS_DIR / "gait_model.joblib")

print("Saved gait model to:", MODELS_DIR / "gait_model.joblib")
print("Rows used:", len(df))
print("Features used:", FEATURE_COLUMNS)
print("Classes:", sorted(y.unique().tolist()))
print("Unique participants:", groups.nunique())
