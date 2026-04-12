#Final gait alignment pipeline
#Segments aligned data into fixed windows and computes statistical gait features

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = BASE_DIR / "data/processed/aligned"
OUTPUT_FILE = BASE_DIR / "data/processed/all_window_features.csv"

window_size = 10  # seconds
min_samples = 20

all_rows = []

aligned_files = sorted(INPUT_DIR.glob("*_aligned.csv"))

print("Found files:", len(aligned_files))

for file_path in aligned_files:
    print(f"Processing {file_path.name}...")

    df = pd.read_csv(file_path)
    df = df.sort_values("time_sec").copy()

    start_time = df["time_sec"].min()
    end_time = df["time_sec"].max()
    current_start = start_time

    while current_start < end_time:
        current_end = current_start + window_size

        window = df[
            (df["time_sec"] >= current_start) &
            (df["time_sec"] < current_end)
        ].copy()

        if len(window) >= min_samples:
            window["magnitude"] = (window["x"]**2 + window["y"]**2 + window["z"]**2) ** 0.5
            mean_tac = window["TAC_Reading"].mean()

            row = {
                "pid": window["pid"].iloc[0],
                "window_start": current_start,
                "window_end": current_end,
                "n_samples": len(window),

                "mean_x": window["x"].mean(),
                "mean_y": window["y"].mean(),
                "mean_z": window["z"].mean(),

                "std_x": window["x"].std(),
                "std_y": window["y"].std(),
                "std_z": window["z"].std(),

                "mean_magnitude": window["magnitude"].mean(),
                "std_magnitude": window["magnitude"].std(),

                "mean_TAC": mean_tac,
                "label": int(mean_tac >= 0.08)
            }

            all_rows.append(row)

        current_start = current_end

features_df = pd.DataFrame(all_rows)

print("\nFinal shape:", features_df.shape)
print("\nParticipants:", features_df["pid"].nunique())
print("\nLabel counts:")
print(features_df["label"].value_counts())

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
features_df.to_csv(OUTPUT_FILE, index=False)

print(f"\nSaved to: {OUTPUT_FILE}")
