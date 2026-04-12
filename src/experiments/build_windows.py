from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
file_path = BASE_DIR / "data/processed/aligned/SA0297_aligned.csv"

df = pd.read_csv(file_path)
df = df.sort_values("time_sec")

start_time = df["time_sec"].min()
end_time = df["time_sec"].max()

print("Start:", start_time)
print("End:", end_time)

window_size = 10
current_start = start_time

for i in range(3):
    current_end = current_start + window_size
    window = df[(df["time_sec"] >= current_start) & (df["time_sec"] < current_end)]

    print(f"Window {i+1}: {current_start} to {current_end} -> {len(window)} rows")
    current_start = current_end