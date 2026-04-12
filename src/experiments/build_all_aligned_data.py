from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
ACCEL_FILE = BASE_DIR / "data/raw/archive/all_accelerometer_data_pids_13.csv"
TAC_DIR = BASE_DIR / "data/raw/archive/clean_tac"
OUTPUT_DIR = BASE_DIR / "data/processed/aligned"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("SCRIPT STARTED")
print("BASE_DIR:", BASE_DIR)
print("ACCEL_FILE:", ACCEL_FILE)
print("TAC_DIR:", TAC_DIR)
print("ACCEL exists:", ACCEL_FILE.exists())
print("TAC dir exists:", TAC_DIR.exists())

def main():
    print("Inside main()")
    accel_df = pd.read_csv(ACCEL_FILE)
    print("Loaded accel shape:", accel_df.shape)
    print("Columns:", accel_df.columns.tolist())

    participant_ids = sorted(accel_df["pid"].dropna().unique())
    print("Participant IDs:", participant_ids)
    print("Total participants:", len(participant_ids))

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("ERROR:", e)