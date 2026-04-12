#Final gait alignment pipeline
#Aligns accelerometer data with TAC readings and generates labeled time-series data per participant

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
ACCEL_FILE = BASE_DIR / "data/raw/archive/all_accelerometer_data_pids_13.csv"
TAC_DIR = BASE_DIR / "data/raw/archive/clean_tac"
OUTPUT_DIR = BASE_DIR / "data/processed/aligned"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def build_aligned_data(participant_id: str, accel_df: pd.DataFrame) -> pd.DataFrame | None:
    participant_df = accel_df[accel_df["pid"] == participant_id].copy()
    if participant_df.empty:
        return None

    tac_file = TAC_DIR / f"{participant_id}_clean_TAC.csv"
    if not tac_file.exists():
        print(f"Skipping {participant_id}: TAC file not found")
        return None

    tac_df = pd.read_csv(tac_file)

    participant_df = participant_df.dropna(subset=["time", "x", "y", "z"])
    tac_df = tac_df.dropna(subset=["timestamp", "TAC_Reading"])

    participant_df["time_sec"] = participant_df["time"].astype(float) / 1000.0
    tac_df["time_sec"] = tac_df["timestamp"].astype(float)

    participant_df = participant_df.sort_values("time_sec")
    tac_df = tac_df.sort_values("time_sec")

    aligned_df = pd.merge_asof(
        participant_df,
        tac_df,
        on="time_sec",
        direction="nearest",
        tolerance=30
    )

    aligned_df = aligned_df.dropna(subset=["TAC_Reading"])
    if aligned_df.empty:
        print(f"Skipping {participant_id}: no valid aligned rows")
        return None

    aligned_df["TAC_Reading"] = aligned_df["TAC_Reading"].clip(lower=0)
    aligned_df["label"] = (aligned_df["TAC_Reading"] >= 0.08).astype(int)

    return aligned_df


def main():
    print("Loading accelerometer data...")
    accel_df = pd.read_csv(ACCEL_FILE)

    participant_ids = sorted(accel_df["pid"].dropna().unique())
    all_data = []

    for pid in participant_ids:
        print(f"Processing {pid}...")
        aligned_df = build_aligned_data(pid, accel_df)

        if aligned_df is None:
            continue

        output_file = OUTPUT_DIR / f"{pid}_aligned.csv"
        aligned_df.to_csv(output_file, index=False)
        all_data.append(aligned_df)

    if all_data:
        final_df = pd.concat(all_data, ignore_index=True)
        final_df.to_csv(BASE_DIR / "data/processed/all_participants_aligned.csv", index=False)
        print("Saved combined aligned dataset")
    else:
        print("No aligned datasets created")


if __name__ == "__main__":
    main()
