import csv
import os
import re
import time
import random
from typing import Any, Dict, List, Set

import requests

OUTPUT_FILE = "Data/chotot_hanoi_raw.csv"
TARGET_ROWS = 10000
RESUME = True

API_URL = "https://gateway.chotot.com/v1/public/ad-listing"
REGION_HANOI = 12000
LIMIT = 50

SLEEP_MIN = 4
SLEEP_MAX = 9
MAX_OFFSETS_PER_QUERY = 120
EMPTY_LIMIT_PER_QUERY = 12

QUERY_LIST = [
    "",
    "nhà riêng",
    "nhà mặt phố",
    "chung cư",
    "căn hộ",
    "biệt thự",
    "liền kề",
    "đất",
    "đất nền",
    "ô tô",
    "gara",
    "sổ đỏ",
    "mặt tiền",
    "Cầu Giấy",
    "Đống Đa",
    "Thanh Xuân",
    "Hà Đông",
    "Long Biên",
    "Tây Hồ",
    "Hoàng Mai",
    "Nam Từ Liêm",
    "Bắc Từ Liêm",
]

FIELDNAMES = [
    "source", "district", "property_type", "date", "timestamp",
    "title", "price", "area", "location", "link", "card_text",
    "bedroom", "bathroom", "floors", "frontage", "road_width",
    "car_access", "legal_status", "house_direction", "description",
]

def clean_text(x: Any) -> str:
    return re.sub(r"\s+", " ", str(x or "")).strip()

def strip_accents(text: str) -> str:
    text = (text or "").lower()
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

def extract_number(pattern: str, text: str) -> str:
    m = re.search(pattern, text, flags=re.IGNORECASE)
    return m.group(1).replace(",", ".") if m else ""

def extract_features(title: str, body: str) -> Dict[str, Any]:
    text = strip_accents(f"{title} {body}")
    return {
        "bedroom": extract_number(r"(\d+)\s*(?:pn|phong ngu|ngu)\b", text),
        "bathroom": extract_number(r"(\d+)\s*(?:wc|toilet|phong tam)\b", text),
        "floors": extract_number(r"(\d+)\s*(?:tang|lau)\b", text),
        "frontage": extract_number(r"(?:mt|mat tien)\s*:?\s*(\d+[\.,]?\d*)", text),
        "road_width": extract_number(r"(?:duong|ngo|hem)\s*(?:rong)?\s*:?\s*(\d+[\.,]?\d*)\s*m", text),
        "car_access": 1 if any(k in text for k in ["oto", "o to", "gara", "garage", "xe hoi"]) else 0,
        "legal_status": "co_giay_to" if any(k in text for k in ["so do", "so hong", "phap ly"]) else "",
        "house_direction": next((d for d in ["dong bac","tay bac","dong nam","tay nam","dong","tay","nam","bac"] if f"huong {d}" in text), ""),
    }

def normalize_property_type(ad: Dict[str, Any]) -> str:
    text = strip_accents(" ".join([
        clean_text(ad.get("subject")),
        clean_text(ad.get("body")),
        clean_text(ad.get("category_name")),
    ]))
    if any(k in text for k in ["chung cu", "can ho", "apartment"]):
        return "can_ho_chung_cu"
    if any(k in text for k in ["biet thu", "lien ke", "villa"]):
        return "biet_thu_lien_ke"
    if any(k in text for k in ["mat pho", "mat tien"]):
        return "nha_mat_pho"
    if re.search(r"\bdat\b", text):
        return "dat"
    return "nha_rieng"

def make_key(row: Dict[str, Any]) -> str:
    if row.get("link"):
        return row["link"]
    return f"{row.get('source')}|{strip_accents(row.get('title',''))}|{row.get('area')}|{row.get('price')}"

def load_existing() -> tuple[List[Dict[str, Any]], Set[str]]:
    rows, seen = [], set()
    if RESUME and os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
                seen.add(make_key(row))
        print(f"Resume: đã nạp {len(rows)} dòng từ {OUTPUT_FILE}")
    return rows, seen

def append_rows(rows: List[Dict[str, Any]]):
    if not rows:
        return
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    file_exists = os.path.exists(OUTPUT_FILE)
    with open(OUTPUT_FILE, "a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)

def headers():
    return {
        "User-Agent": random.choice([
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/121 Safari/537.36",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120 Safari/537.36",
        ]),
        "Accept": "application/json,text/plain,*/*",
        "Referer": "https://www.nhatot.com/",
    }

def crawl_query(query: str, seen: Set[str], total: int) -> int:
    print(f"\nCHOTOT QUERY: {query if query else '[ALL]'}")

    empty_rounds = 0

    for i in range(MAX_OFFSETS_PER_QUERY):
        if total >= TARGET_ROWS:
            break

        offset = i * LIMIT
        params = {
            "region_v2": REGION_HANOI,
            "cg": 1000,
            "limit": LIMIT,
            "o": offset,
            "st": "s",
            "f": "p",
        }
        if query:
            params["q"] = query

        try:
            r = requests.get(API_URL, params=params, headers=headers(), timeout=20)

            if r.status_code in [403, 429]:
                wait = 60 + random.randint(0, 40)
                print(f"Query '{query}' offset {offset}: HTTP {r.status_code}, nghỉ {wait}s...")
                time.sleep(wait)
                continue

            if r.status_code != 200:
                print(f"Query '{query}' offset {offset}: HTTP {r.status_code}")
                break

            ads = r.json().get("ads", [])
            new_rows = []

            for ad in ads:
                title = clean_text(ad.get("subject"))
                body = clean_text(ad.get("body"))
                price = ad.get("price")
                area = ad.get("size") or ad.get("area") or ad.get("square")

                if price in [None, ""] or area in [None, ""]:
                    continue

                ad_id = ad.get("ad_id") or ad.get("list_id")
                district = clean_text(ad.get("area_name") or ad.get("district_name") or "")
                ward = clean_text(ad.get("ward_name") or "")
                location = clean_text(" ".join([ward, district, "Hà Nội"]).strip())
                card_text = clean_text(f"{title} {body}")
                features = extract_features(title, body)

                row = {
                    "source": "chotot",
                    "district": district or "Ha Noi",
                    "property_type": normalize_property_type(ad),
                    "date": clean_text(ad.get("date")),
                    "timestamp": ad.get("list_time") or "",
                    "title": title,
                    "price": price,
                    "area": area,
                    "location": location,
                    "link": f"https://www.nhatot.com/mua-ban-bat-dong-san-ha-noi/{ad_id}.htm" if ad_id else "",
                    "card_text": card_text[:500],
                    "description": body[:500],
                    **features,
                }

                key = make_key(row)
                if key in seen:
                    continue
                seen.add(key)
                new_rows.append(row)

            if new_rows:
                if total + len(new_rows) > TARGET_ROWS:
                    new_rows = new_rows[:TARGET_ROWS - total]
                append_rows(new_rows)
                total += len(new_rows)
                empty_rounds = 0
                print(f"Query '{query}' offset {offset}: +{len(new_rows)} tin. Tổng: {total}")
            else:
                empty_rounds += 1
                print(f"Query '{query}' offset {offset}: 0 tin mới.")
                if empty_rounds >= EMPTY_LIMIT_PER_QUERY:
                    print(f"Query '{query}': {EMPTY_LIMIT_PER_QUERY} offset liên tiếp không có tin mới, chuyển query.")
                    break

            time.sleep(random.uniform(SLEEP_MIN, SLEEP_MAX))

        except KeyboardInterrupt:
            raise
        except Exception as e:
            print(f"Lỗi query '{query}' offset {offset}: {e}")
            time.sleep(10)

    return total

def main():
    all_rows, seen = load_existing()
    total = len(all_rows)

    try:
        for query in QUERY_LIST:
            if total >= TARGET_ROWS:
                break
            total = crawl_query(query, seen, total)
    except KeyboardInterrupt:
        print("Đã dừng bằng Ctrl+C.")

    print(f"DONE Chotot multi-query. Tổng dòng hiện có: {total}. File: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
