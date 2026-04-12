from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
ACCEL_FILE = BASE_DIR / "data/raw/archive/all_accelerometer_data_pids_13.csv"

participant_id = "SA0297"

print("Loading accelerometer data...")
df = pd.read_csv(ACCEL_FILE)

print("Dataset shape:", df.shape)
print(df.head())

# Filter one participant
participant_df = df[df["pid"] == participant_id].copy()

print("\nParticipant:", participant_id)
print("Participant data shape:", participant_df.shape)
print(participant_df.head())

# Load TAC data
tac_file = BASE_DIR / f"data/raw/archive/clean_tac/{participant_id}_clean_TAC.csv"
tac_df = pd.read_csv(tac_file)

print("\nTAC data shape:", tac_df.shape)
print(tac_df.head())

# Convert timestamps to same unit and same dtype
participant_df["time_sec"] = participant_df["time"].astype(float) / 1000.0
tac_df["time_sec"] = tac_df["timestamp"].astype(float)

# Sort for merge_asof
participant_df = participant_df.sort_values("time_sec")
tac_df = tac_df.sort_values("time_sec")

# Align each motion row to nearest TAC reading
aligned_df = pd.merge_asof(
    participant_df,
    tac_df,
    on="time_sec",
    direction="nearest"
)

print("\nAligned dataset shape:", aligned_df.shape)
print(aligned_df.head())

# Clean TAC values
aligned_df["TAC_Reading"] = aligned_df["TAC_Reading"].clip(lower=0)

# Create binary label
aligned_df["label"] = (aligned_df["TAC_Reading"] >= 0.08).astype(int)

print("\nLabel counts:")
print(aligned_df["label"].value_counts())

print("\nFinal dataset preview:")
print(aligned_df[["pid", "time_sec", "x", "y", "z", "TAC_Reading", "label"]].head())

# Save processed file
output_file = BASE_DIR / f"data/processed/{participant_id}_aligned.csv"
output_file.parent.mkdir(parents=True, exist_ok=True)
aligned_df.to_csv(output_file, index=False)

print(f"\nSaved aligned dataset to: {output_file}")