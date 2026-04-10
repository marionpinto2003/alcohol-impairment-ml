import pandas as pd
from extract_features import extract_speech_features

manifest = pd.read_csv("data/processed/alc_manifest.csv")
features = []

for _, row in manifest.iterrows():
    file_path = row["file_path"]
    label = row["label_code"]
    session_id = row["session_id"]
    file_name = row["file_name"]
    take_id = row["take_id"]

    try:
        extracted = extract_speech_features(file_path)

        feature_row = {
            "session_id": session_id,
            "file_name": file_name,
            "take_id": take_id,
            "label": label,
        }

        feature_row.update(extracted)
        features.append(feature_row)

    except Exception as e:
        print("Error:", file_path)
        print("Reason:", e)

df = pd.DataFrame(features)

print(df.head())
print("Shape:", df.shape)

df.to_csv("data/processed/all_mfcc_features_v2.csv", index=False)

print("Saved features to data/processed/all_mfcc_features_v2.csv")
