import pandas as pd

INPUT_FILE = "Data/hanoi_realestate_merged_clean.csv"
OUTPUT_FILE = "Data/hanoi_realestate_merged_clean.csv"

df = pd.read_csv(INPUT_FILE)
df["date_clean"] = pd.to_datetime(df["date_clean"], errors="coerce")
print("NaT trước khi sửa:", df["date_clean"].isna().sum())

df = df.dropna(subset=["date_clean"]).copy()
df["date_clean"] = df["date_clean"].dt.strftime("%Y-%m-%d")

df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
print("DONE:", len(df))
print("Ngày min:", df["date_clean"].min())
print("Ngày max:", df["date_clean"].max())
