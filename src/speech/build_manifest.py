from pathlib import Path
import pandas as pd
BASE_DIR = Path("/Users/tessapinto/Downloads/ALC")
OUTPUT_FILE = Path("/Users/tessapinto/Downloads/alcohol-impairment/data/processed/alc_manifest.csv")

rows = []

for wav_path in BASE_DIR.rglob("*.wav"):
    session_id = wav_path.parent.name
    parts = wav_path.stem.split("_")   # e.g. 0091009007_h_00

    label_code = parts[1] if len(parts) > 1 else None
    take_id = parts[2] if len(parts) > 2 else None

    rows.append({
        "file_path": str(wav_path),
        "session_id": session_id,
        "file_name": wav_path.name,
        "label_code": label_code,
        "take_id": take_id,
    })

df = pd.DataFrame(rows)
print(df.head())
print("\nShape:", df.shape)
print("\nLabel counts:")
print(df["label_code"].value_counts())

out_path = Path("/Users/tessapinto/Downloads/alcohol-impairment/data/processed/alc_manifest.csv")
df.to_csv(out_path, index=False)
print(f"\nSaved to: {out_path}")
