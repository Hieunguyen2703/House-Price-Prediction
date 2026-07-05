import os
import re
from datetime import datetime, timedelta
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import pandas as pd

CHOTOT_FILE = "Data/chotot_hanoi_raw.csv"
BDS_CITYWIDE_FILE = "Data/batdongsan_hanoi_citywide_raw.csv"

OUTPUT_FILE = "Data/hanoi_realestate_merged_clean.csv"

def strip_accents(text):
    text = str(text or "").lower()
    rep = {
        "à":"a","á":"a","ạ":"a","ả":"a","ã":"a","â":"a","ầ":"a","ấ":"a","ậ":"a","ẩ":"a","ẫ":"a","ă":"a","ằ":"a","ắ":"a","ặ":"a","ẳ":"a","ẵ":"a",
        "è":"e","é":"e","ẹ":"e","ẻ":"e","ẽ":"e","ê":"e","ề":"e","ế":"e","ệ":"e","ể":"e","ễ":"e",
        "ì":"i","í":"i","ị":"i","ỉ":"i","ĩ":"i",
        "ò":"o","ó":"o","ọ":"o","ỏ":"o","õ":"o","ô":"o","ồ":"o","ố":"o","ộ":"o","ổ":"o","ỗ":"o","ơ":"o","ờ":"o","ớ":"o","ợ":"o","ở":"o","ỡ":"o",
        "ù":"u","ú":"u","ụ":"u","ủ":"u","ũ":"u","ư":"u","ừ":"u","ứ":"u","ự":"u","ử":"u","ữ":"u",
        "ỳ":"y","ý":"y","ỵ":"y","ỷ":"y","ỹ":"y","đ":"d",
    }
    for k, v in rep.items():
        text = text.replace(k, v)
    return text

def convert_area(a):
    if pd.isna(a):
        return np.nan
    s = str(a).lower().replace(",", ".")
    nums = re.findall(r"\d+\.?\d*", s)
    if not nums:
        return np.nan
    try:
        val = float(nums[0])
        if 5 <= val <= 2000:
            return val
    except Exception:
        pass
    return np.nan

def convert_price(p, area=None):
    if pd.isna(p):
        return np.nan
    if isinstance(p, (int, float)) and not pd.isna(p):
        val = float(p)
        if val > 1_000_000:
            return val / 1_000_000  
        return val

    s = str(p).lower().replace(",", ".").strip()
    s_norm = strip_accents(s)

    if "thoa thuan" in s_norm:
        return np.nan

    nums = re.findall(r"\d+\.?\d*", s_norm)
    if not nums:
        return np.nan

    try:
        val = float(nums[0])
    except Exception:
        return np.nan

    if "ty" in s_norm:
        return val * 1000
    if "trieu/m" in s_norm or "trieu /m" in s_norm or "trieu/m2" in s_norm:
        if area and not pd.isna(area):
            return val * area
        return np.nan
    if "trieu" in s_norm:
        return val
    if val > 1_000_000:
        return val / 1_000_000

    return np.nan

def convert_date(row):
    ts = row.get("timestamp")
    if pd.notna(ts) and str(ts).strip():
        try:
            ts = int(float(ts))
            if ts > 1_000_000_000:
                return datetime.fromtimestamp(ts).date()
        except Exception:
            pass

    d = str(row.get("date") or "").lower()
    now = datetime.now()

    if "hôm nay" in d or "hom nay" in strip_accents(d):
        return now.date()
    if "hôm qua" in d or "hom qua" in strip_accents(d):
        return (now - timedelta(days=1)).date()

    nums = re.findall(r"\d+", d)
    if nums:
        n = int(nums[0])
        d_norm = strip_accents(d)
        if "ngay" in d_norm:
            return (now - timedelta(days=n)).date()
        if "tuan" in d_norm:
            return (now - timedelta(weeks=n)).date()
        if "thang" in d_norm:
            return (now - timedelta(days=30*n)).date()

    try:
        return pd.to_datetime(d, dayfirst=True, errors="coerce").date()
    except Exception:
        return now.date()

def segment_price(price):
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

def extract_interior_status(row):
    text = " ".join([
        str(row.get("title", "")),
        str(row.get("description", "")),
        str(row.get("card_text", ""))
    ]).lower()

    replacements = {
        "ộ": "o", "ố": "o", "ồ": "o", "ổ": "o", "ỗ": "o",
        "ơ": "o", "ờ": "o", "ớ": "o", "ở": "o", "ỡ": "o", "ợ": "o",
        "ă": "a", "ắ": "a", "ằ": "a", "ẳ": "a", "ẵ": "a", "ặ": "a",
        "â": "a", "ấ": "a", "ầ": "a", "ẩ": "a", "ẫ": "a", "ậ": "a",
        "đ": "d",
        "ư": "u", "ứ": "u", "ừ": "u", "ử": "u", "ữ": "u", "ự": "u",
        "ê": "e", "ế": "e", "ề": "e", "ể": "e", "ễ": "e", "ệ": "e",
        "í": "i", "ì": "i", "ỉ": "i", "ĩ": "i", "ị": "i",
        "ý": "y", "ỳ": "y", "ỷ": "y", "ỹ": "y", "ỵ": "y",
    }

    for k, v in replacements.items():
        text = text.replace(k, v)

    if any(k in text for k in [
        "noi that cao cap", "full noi that cao cap", "noi that nhap khau",
        "noi that xin", "noi that dep", "noi that sang trong"
    ]):
        return "high_end_furniture"

    if any(k in text for k in [
        "full noi that", "day du noi that", "de lai noi that",
        "co noi that", "noi that day du"
    ]):
        return "full_furniture"

    if any(k in text for k in [
        "noi that co ban", "co ban", "ban giao co ban"
    ]):
        return "basic_furniture"

    if any(k in text for k in [
        "nha tho", "ban giao tho", "tho hoan thien",
        "chua noi that", "khong noi that"
    ]):
        return "raw"

    return "unknown"

def split_location(location):
    text = str(location or "")
    parts = [p.strip() for p in text.split(",") if p.strip()]
    ward, street = "unknown", "unknown"

    for p in parts:
        p_norm = strip_accents(p)
        if any(k in p_norm for k in ["phuong", "xa", "thi tran"]):
            ward = p
        if any(k in p_norm for k in ["duong", "pho", "ngo", "hem"]):
            street = p

    return pd.Series([ward, street])

def read_if_exists(path):
    if os.path.exists(path):
        print(f"Đọc {path}")
        return pd.read_csv(path)
    return pd.DataFrame()

def main():
    dfs = [
        read_if_exists(CHOTOT_FILE),
        read_if_exists(BDS_CITYWIDE_FILE),
       
    ]
    df = pd.concat([x for x in dfs if not x.empty], ignore_index=True)

    if df.empty:
        print("Không có file raw nào để merge.")
        return

    print("Tổng dòng raw:", len(df))

    required_cols = [
        "source","district","property_type","date","timestamp","title","price","area",
        "location","link","card_text","bedroom","bathroom","floors","frontage",
        "road_width","car_access","legal_status","house_direction","description"
    ]
    for c in required_cols:
        if c not in df.columns:
            df[c] = ""

    df["link"] = df["link"].fillna("").astype(str)
    df = df.drop_duplicates(subset=["link"], keep="first")
    print("Sau drop duplicate link:", len(df))

    full_text = (
        df["location"].fillna("").astype(str) + " " +
        df["title"].fillna("").astype(str) + " " +
        df["description"].fillna("").astype(str) + " " +
        df["card_text"].fillna("").astype(str)
    ).map(strip_accents)

    bad_locations = [
        "ho chi minh", "hcm", "tp hcm", "can gio", "ha long", "quang ninh",
        "hung yen", "ecopark", "binh duong", "dong nai", "hai phong", "da nang"
    ]
    bad_pattern = "|".join(bad_locations)
    df = df[~full_text.str.contains(bad_pattern, na=False)].copy()
    print("Sau lọc sai khu vực rõ ràng:", len(df))

    df["area_clean"] = df["area"].apply(convert_area)
    df["price_clean"] = df.apply(lambda r: convert_price(r["price"], r["area_clean"]), axis=1)

    df = df.dropna(subset=["area_clean", "price_clean"])
    df = df[(df["area_clean"] >= 10) & (df["area_clean"] <= 1000)]
    df = df[(df["price_clean"] >= 500) & (df["price_clean"] <= 100000)]

    df["price_per_m2"] = df["price_clean"] / df["area_clean"]
    df = df[(df["price_per_m2"] >= 5) & (df["price_per_m2"] <= 1000)]

    df["interior_status"] = df.apply(extract_interior_status, axis=1)

    df["date_clean"] = df.apply(convert_date, axis=1).astype(str)
    df["segment"] = df["price_clean"].apply(segment_price)

    numeric_cols = ["bedroom", "bathroom", "floors", "frontage", "road_width"]
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["car_access"] = pd.to_numeric(df["car_access"], errors="coerce").fillna(0).astype(int)

    df[["ward", "street"]] = df["location"].apply(split_location)

    final_cols = [
        "source", "district", "ward", "street", "property_type",
        "date_clean", "timestamp", "title", "price_clean", "area_clean",
        "price_per_m2", "segment", "bedroom", "bathroom", "floors",
        "frontage", "road_width", "car_access", "legal_status",
        "house_direction", "description", "link", "interior_status",
    ]

    df = df[final_cols].sort_values("date_clean").reset_index(drop=True)

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print("DONE clean:", OUTPUT_FILE)
    print("Số dòng clean:", len(df))
    print("\nTheo source:")
    print(df["source"].value_counts(dropna=False))
    print("\nTheo segment:")
    print(df["segment"].value_counts(dropna=False))
    print("\nSố ngày khác nhau:", df["date_clean"].nunique())

if __name__ == "__main__":
    main()
