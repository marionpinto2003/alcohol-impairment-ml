from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ALC_BASE_DIR = PROJECT_ROOT.parent / "ALC"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "alc_manifest.csv"

rows = []

for wav_path in ALC_DIR.rglob("*.wav"):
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

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved to: {OUTPUT_FILE}")
