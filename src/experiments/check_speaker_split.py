import pandas as pd
from sklearn.model_selection import GroupKFold

DATA_PATH = "/Users/tessapinto/Downloads/alcohol-impairment/data/processed/all_mfcc_features_v2.csv"

df = pd.read_csv(DATA_PATH)

df["speaker_id"] = df["file_name"].str[:3]
df["label"] = df["label"].map({"h": 0, "m": 1})

feature_cols = [
    col for col in df.columns
    if col.startswith("mfcc_") or col.startswith("delta_")
]

X = df[feature_cols]
y = df["label"]
groups = df["speaker_id"]

gkf = GroupKFold(n_splits=5)

for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups), start=1):
    train_speakers = set(df.iloc[train_idx]["speaker_id"])
    test_speakers = set(df.iloc[test_idx]["speaker_id"])

    overlap = train_speakers.intersection(test_speakers)

    print(f"\nFold {fold}")
    print("Train rows:", len(train_idx))
    print("Test rows:", len(test_idx))
    print("Train speakers:", len(train_speakers))
    print("Test speakers:", len(test_speakers))
    print("Overlap speakers:", len(overlap))
    print("Test label counts:")
    print(df.iloc[test_idx]["label"].value_counts().sort_index())
