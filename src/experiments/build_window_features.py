from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data/processed/aligned/SA0297_aligned.csv"
OUTPUT_FILE = BASE_DIR / "data/processed/SA0297_window_features.csv"

df = pd.read_csv(INPUT_FILE)
df = df.sort_values("time_sec").copy()

start_time = df["time_sec"].min()
end_time = df["time_sec"].max()

window_size = 10  # seconds
current_start = start_time
rows = []

while current_start < end_time:
    current_end = current_start + window_size

    window = df[
        (df["time_sec"] >= current_start) &
        (df["time_sec"] < current_end)
    ]

    if len(window) >= 20:
        window["magnitude"] = (window["x"] ** 2 + window["y"] ** 2 + window["z"] ** 2) ** 0.5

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

        rows.append(row)

    current_start = current_end

features_df = pd.DataFrame(rows)

print(features_df.head())
print("Shape:", features_df.shape)
print("Label counts:")
print(features_df["label"].value_counts())

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
features_df.to_csv(OUTPUT_FILE, index=False)

print("Saved to:", OUTPUT_FILE)