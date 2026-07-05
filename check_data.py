import pandas as pd

df = pd.read_csv("Data/hanoi_realestate_merged_clean.csv")

print("Tổng dòng clean:", len(df))
print("\nTheo nguồn:")
print(df["source"].value_counts())

print("\nTheo phân khúc:")
print(df["segment"].value_counts())

print("\nTheo loại BĐS:")
print(df["property_type"].value_counts())

print("\nSố ngày khác nhau:", df["date_clean"].nunique())
print("Ngày min:", df["date_clean"].min())
print("Ngày max:", df["date_clean"].max())

print("\nMissing values:")
print(df.isnull().sum())

df = pd.read_csv("Data/hanoi_realestate_merged_clean.csv")

def new_segment(price):
    if price < 5000:
        return "low_under_5b"
    elif price <= 10000:
        return "mid_5_10b"
    elif price <= 20000:
        return "upper_10_20b"
    elif price <= 50000:
        return "high_20_50b"
    else:
        return "luxury_over_50b"

df["new_segment"] = df["price_clean"].apply(new_segment)

print(df["new_segment"].value_counts())
print(df.groupby("new_segment")["price_clean"].agg(["count", "min", "max", "mean", "median"]))