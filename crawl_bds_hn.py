# pyrefly: ignore [missing-import]
import undetected_chromedriver as uc
import csv
import os
import re
import time
import random
from typing import Any
# pyrefly: ignore [missing-import]
from bs4 import BeautifulSoup

OUTPUT_FILE = "Data/batdongsan_hanoi_citywide_raw.csv"
TARGET_ROWS = 10000
RESUME = True

BASE_URL = "https://batdongsan.com.vn"
MAX_PAGES_PER_TYPE = 250
EMPTY_PAGE_LIMIT = 10

property_sources = {
    "nha_rieng": "ban-nha-rieng-ha-noi",
    "nha_mat_pho": "ban-nha-mat-pho-ha-noi",
    "can_ho_chung_cu": "ban-can-ho-chung-cu-ha-noi",
    "biet_thu_lien_ke": "ban-nha-biet-thu-lien-ke-ha-noi",
    "dat": "ban-dat-ha-noi",
}

district_keywords = {
    "Hoan Kiem": ["hoan kiem", "hoàn kiếm"],
    "Ba Dinh": ["ba dinh", "ba đình"],
    "Hai Ba Trung": ["hai ba trung", "hai bà trưng"],
    "Dong Da": ["dong da", "đống đa"],
    "Tay Ho": ["tay ho", "tây hồ"],
    "Cau Giay": ["cau giay", "cầu giấy"],
    "Thanh Xuan": ["thanh xuan", "thanh xuân"],
    "Hoang Mai": ["hoang mai", "hoàng mai"],
    "Long Bien": ["long bien", "long biên"],
    "Ha Dong": ["ha dong", "hà đông"],
    "Nam Tu Liem": ["nam tu liem", "nam từ liêm"],
    "Bac Tu Liem": ["bac tu liem", "bắc từ liêm"],
}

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

def infer_district(location: str, title: str, card_text: str) -> str:
    text_raw = f"{location} {title} {card_text}"
    text_norm = strip_accents(text_raw)
    for district, keys in district_keywords.items():
        for key in keys:
            if strip_accents(key) in text_norm:
                return district
    return "Ha Noi"

def get_first_text(card, selectors):
    for selector in selectors:
        elem = card.select_one(selector)
        if elem:
            txt = clean_text(elem.get_text(" ", strip=True))
            if txt:
                return txt
    return ""

def extract_number(pattern, text):
    m = re.search(pattern, text, flags=re.IGNORECASE)
    return m.group(1).replace(",", ".") if m else ""

def extract_features(title, card_text):
    text = strip_accents(f"{title} {card_text}")
    bedroom = extract_number(r"(\d+)\s*(?:pn|phong ngu|ngu)\b", text)
    bathroom = extract_number(r"(\d+)\s*(?:wc|toilet|phong tam)\b", text)
    floors = extract_number(r"(\d+)\s*(?:tang|lau)\b", text)
    frontage = extract_number(r"(?:mt|mat tien)\s*:?\s*(\d+[\.,]?\d*)", text)
    road_width = extract_number(r"(?:duong|ngo|hem)\s*(?:rong)?\s*:?\s*(\d+[\.,]?\d*)\s*m", text)

    return {
        "bedroom": bedroom,
        "bathroom": bathroom,
        "floors": floors,
        "frontage": frontage,
        "road_width": road_width,
        "car_access": 1 if any(k in text for k in ["oto", "o to", "gara", "garage", "xe hoi"]) else 0,
        "legal_status": "co_giay_to" if any(k in text for k in ["so do", "so hong", "phap ly"]) else "",
        "house_direction": next((d for d in ["dong bac","tay bac","dong nam","tay nam","dong","tay","nam","bac"] if f"huong {d}" in text), ""),
    }

def make_key(row):
    return row.get("link") or f"{row.get('source')}|{strip_accents(row.get('title',''))}|{row.get('area')}|{row.get('price')}"

def load_existing():
    rows, seen = [], set()
    if RESUME and os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
                seen.add(make_key(row))
        print(f"Resume: đã nạp {len(rows)} dòng từ {OUTPUT_FILE}")
    return rows, seen

def append_rows(rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    file_exists = os.path.exists(OUTPUT_FILE)
    with open(OUTPUT_FILE, "a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)

def parse_page(html, property_type):
    soup = BeautifulSoup(html, "html.parser")
    cards = soup.find_all("div", class_="js__card")
    if not cards:
        cards = soup.select("div.re__card, div[class*='card']")

    rows = []
    for card in cards:
        title = get_first_text(card, ["span.pr-title", "h3", ".re__card-title", "[class*='title']"])
        price = get_first_text(card, ["span.re__card-config-price", "[class*='price']"])
        area = get_first_text(card, ["span.re__card-config-area", "[class*='area']"])
        location = get_first_text(card, ["div.re__card-location", "[class*='location']", "[class*='address']"])
        date = get_first_text(card, ["span.re__card-published-info-published-at", "[class*='published']", "[class*='date']"])

        a = card.find("a", href=True)
        link = ""
        if a:
            href = a.get("href", "")
            link = href if href.startswith("http") else BASE_URL + href

        card_text = clean_text(card.get_text(" ", strip=True))

        if not price:
            m = re.search(r"(\d+[\.,]?\d*)\s*(tỷ|ty|triệu|trieu)", card_text, flags=re.IGNORECASE)
            price = m.group(0) if m else ""
        if not area:
            m = re.search(r"(\d+[\.,]?\d*)\s*m[²2]", card_text, flags=re.IGNORECASE)
            area = m.group(0) if m else ""

        if price and area:
            features = extract_features(title, card_text)
            district = infer_district(location, title, card_text)
            rows.append({
                "source": "batdongsan",
                "district": district,
                "property_type": property_type,
                "date": date,
                "timestamp": "",
                "title": title,
                "price": price,
                "area": area,
                "location": location,
                "link": link,
                "card_text": card_text[:500],
                "description": card_text[:500],
                **features,
            })
    return rows

def main():
    all_rows, seen = load_existing()
    total = len(all_rows)

    options = uc.ChromeOptions()
    driver = uc.Chrome(options=options)

    try:
        for property_type, path in property_sources.items():
            if total >= TARGET_ROWS:
                break

            print(f"\nBDS CITY-WIDE: {property_type.upper()}")
            empty_pages = 0

            for page in range(1, MAX_PAGES_PER_TYPE + 1):
                if total >= TARGET_ROWS:
                    break

                url = f"{BASE_URL}/{path}/p{page}"
                print(f"Trang {page}: {url}")

                driver.get(url)
                time.sleep(random.uniform(2, 4))
                driver.execute_script("window.scrollTo(0, document.body.scrollHeight/2);")
                time.sleep(random.uniform(1, 2))
                driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
                time.sleep(random.uniform(2, 4))

                if "captcha" in driver.current_url.lower():
                    print("CAPTCHA: nghỉ để xử lý tay.")
                    time.sleep(30)

                rows = parse_page(driver.page_source, property_type)

                new_rows = []
                for row in rows:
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
                    empty_pages = 0
                    print(f"  +{len(new_rows)} tin. Tổng: {total}")
                else:
                    empty_pages += 1
                    print("0 tin mới.")
                    if empty_pages >= EMPTY_PAGE_LIMIT:
                        print(f"{EMPTY_PAGE_LIMIT} trang liên tiếp 0 tin, chuyển loại BĐS.")
                        break

    except KeyboardInterrupt:
        print("Đã dừng bằng Ctrl+C.")
    finally:
        try:
            driver.quit()
        except Exception:
            pass

    print(f"DONE BDS city-wide. Tổng dòng hiện có: {total}. File: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
