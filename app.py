
# pyrefly: ignore [missing-import]
from flask import Flask, render_template, request
import os, json, csv
# pyrefly: ignore [missing-import]
import joblib
# pyrefly: ignore [missing-import]
import numpy as np
import pandas as pd
import datetime as dt

app = Flask(__name__)

MODEL_DIR = "models_segmented"
DATA_FILE = "Data/hanoi_realestate_merged_clean.csv"

def safe_load(path):
    return joblib.load(path) if os.path.exists(path) else None

global_model = safe_load(os.path.join(MODEL_DIR, "xgb_global.pkl"))
segment_models = {
    "low_under_5b": safe_load(os.path.join(MODEL_DIR, "xgb_low_under_5b.pkl")),
    "mid_5_10b": safe_load(os.path.join(MODEL_DIR, "xgb_mid_5_10b.pkl")),
    "upper_10_20b": safe_load(os.path.join(MODEL_DIR, "xgb_upper_10_20b.pkl")),
    "high_20_50b": safe_load(os.path.join(MODEL_DIR, "xgb_high_20_50b.pkl")),
    "luxury_over_50b": safe_load(os.path.join(MODEL_DIR, "xgb_luxury_over_50b.pkl")),
}
trend_factors = safe_load(os.path.join(MODEL_DIR, "lstm_trend_factors.pkl")) or {
    "low_under_5b": 1.0,
    "mid_5_10b": 1.0,
    "upper_10_20b": 1.0,
    "high_20_50b": 1.0,
    "luxury_over_50b": 1.0,
}

DISTRICTS = [
    "Hoan Kiem", "Ba Dinh", "Hai Ba Trung", "Dong Da", "Tay Ho",
    "Cau Giay", "Thanh Xuan", "Hoang Mai", "Long Bien", "Ha Dong",
    "Nam Tu Liem", "Bac Tu Liem", "Ha Noi"
]

PROPERTY_TYPES = [
    ("nha_rieng", "Nhà riêng"),
    ("nha_mat_pho", "Nhà mặt phố"),
    ("can_ho_chung_cu", "Căn hộ chung cư"),
    ("biet_thu_lien_ke", "Biệt thự / Liền kề"),
    ("dat", "Đất"),
]

LEGAL_STATUS = [("unknown", "Không rõ"), ("co_giay_to", "Có giấy tờ / sổ đỏ")]
HOUSE_DIRECTIONS = [
    ("unknown", "Không rõ"), ("dong", "Đông"), ("tay", "Tây"),
    ("nam", "Nam"), ("bac", "Bắc"), ("dong bac", "Đông Bắc"),
    ("tay bac", "Tây Bắc"), ("dong nam", "Đông Nam"), ("tay nam", "Tây Nam")
]

INTERIOR_STATUS = [
    ("unknown", "Không rõ"),
    ("full_furniture", "Full nội thất"),
    ("high_end_furniture", "Nội thất cao cấp"),
    ("basic_furniture", "Nội thất cơ bản"),
    ("raw", "Bàn giao thô / nhà thô"),
]

def to_float(value, default=0.0):
    try:
        if value is None or str(value).strip() == "":
            return default
        return float(str(value).replace(",", "."))
    except Exception:
        return default

def format_million(v):
    return f"{v:,.0f}".replace(",", ".")

def format_billion(v):
    return f"{v/1000:,.2f}".replace(",", ".")

def infer_segment(price_million):
    if price_million < 5000:
        return "low_under_5b"
    elif price_million <= 10000:
        return "mid_5_10b"
    elif price_million <= 20000:
        return "upper_10_20b"
    elif price_million <= 50000:
        return "high_20_50b"
    else:
        return "luxury_over_50b"

def segment_label(segment):
    return {
        "low_under_5b": "Dưới 5 tỷ",
        "mid_5_10b": "Từ 5–10 tỷ",
        "upper_10_20b": "Từ 10–20 tỷ",
        "high_20_50b": "Từ 20–50 tỷ",
        "luxury_over_50b": "Trên 50 tỷ",
    }.get(segment, segment)

def make_input_dataframe(form):
    today = dt.datetime.now()
    return pd.DataFrame([{
        "area_clean": to_float(form.get("area_clean"), 50),
        "bedroom": to_float(form.get("bedroom"), 3),
        "bathroom": to_float(form.get("bathroom"), 2),
        "floors": to_float(form.get("floors"), 4),
        "frontage": to_float(form.get("frontage"), 4),
        "road_width": to_float(form.get("road_width"), 3),
        "car_access": 1 if form.get("car_access") == "1" else 0,
        "month": today.month,
        "day": today.day,
        "dayofweek": today.weekday(),
        "source": "manual",
        "district": form.get("district", "Ha Noi"),
        "ward": form.get("ward", "unknown") or "unknown",
        "street": form.get("street", "unknown") or "unknown",
        "property_type": form.get("property_type", "nha_rieng"),
        "legal_status": form.get("legal_status", "unknown"),
        "house_direction": form.get("house_direction", "unknown"),
        "interior_status": form.get("interior_status", "unknown") or "unknown",
    }])

def predict_price(form):
    if global_model is None:
        raise RuntimeError("Không tìm thấy models_segmented/xgb_global.pkl. Hãy train model trước.")

    X = make_input_dataframe(form)

    pred_global = float(np.expm1(global_model.predict(X)[0]))
    pred_global = max(pred_global, 100)

    segment = infer_segment(pred_global)
    model = segment_models.get(segment) or global_model

    pred_xgb = float(np.expm1(model.predict(X)[0]))
    pred_xgb = max(pred_xgb, 100)

    factor = float(trend_factors.get(segment, 1.0))
    pred_hybrid = pred_xgb * factor
    trend_percent = (factor - 1) * 100

    return {
        "segment": segment,
        "segment_label": segment_label(segment),
        "pred_xgb": pred_xgb,
        "pred_hybrid": pred_hybrid,
        "factor": factor,
        "trend_percent": trend_percent,
        "pred_xgb_billion": format_billion(pred_xgb),
        "pred_hybrid_billion": format_billion(pred_hybrid),
        "pred_xgb_million": format_million(pred_xgb),
        "pred_hybrid_million": format_million(pred_hybrid),
    }


def save_prediction_log(form, result):
    log_file = "prediction_logs.csv"
    file_exists = os.path.exists(log_file)

    with open(log_file, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)

        if not file_exists:
            writer.writerow([
                "timestamp",
                "district",
                "ward",
                "street",
                "property_type",
                "area_m2",
                "bedroom",
                "bathroom",
                "floors",
                "frontage",
                "road_width",
                "car_access",
                "legal_status",
                "house_direction",
                "interior_status",
                "segment",
                "xgb_segmented_million",
                "lstm_factor",
                "trend_percent",
                "hybrid_million",
                "hybrid_billion"
            ])

        writer.writerow([
            dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            form.get("district", ""),
            form.get("ward", ""),
            form.get("street", ""),
            form.get("property_type", ""),
            to_float(form.get("area_clean"), 0),
            to_float(form.get("bedroom"), 0),
            to_float(form.get("bathroom"), 0),
            to_float(form.get("floors"), 0),
            to_float(form.get("frontage"), 0),
            to_float(form.get("road_width"), 0),
            form.get("car_access", ""),
            form.get("legal_status", ""),
            form.get("house_direction", ""),
            form.get("interior_status", "unknown"),
            result["segment"],
            round(result["pred_xgb"], 2),
            round(result["factor"], 4),
            round(result["trend_percent"], 2),
            round(result["pred_hybrid"], 2),
            round(result["pred_hybrid"] / 1000, 2)
        ])

def load_trend_chart_data(selected_segment=None):
    if not os.path.exists(DATA_FILE):
        return {"labels": [], "datasets": [], "message": f"Không tìm thấy {DATA_FILE}"}

    df = pd.read_csv(DATA_FILE)
    df["date_clean"] = pd.to_datetime(df["date_clean"], errors="coerce")
    df = df.dropna(subset=["date_clean", "price_per_m2", "segment"])

    if df.empty:
        return {"labels": [], "datasets": [], "message": "Không có dữ liệu xu hướng."}

    daily = (
        df.groupby(["date_clean", "segment"], as_index=False)
        .agg(avg_price_per_m2=("price_per_m2", "mean"))
        .sort_values("date_clean")
    )

    labels = sorted(daily["date_clean"].dt.strftime("%Y-%m-%d").unique().tolist())
    show_segments = [selected_segment] if selected_segment else list(daily["segment"].unique())

    names = {
        "low_under_5b": "Dưới 5 tỷ",
        "mid_5_10b": "Từ 5–10 tỷ",
        "upper_10_20b": "Từ 10–20 tỷ",
        "high_20_50b": "Từ 20–50 tỷ",
        "luxury_over_50b": "Trên 50 tỷ",
    }

    datasets = []
    for seg in show_segments:
        sub = daily[daily["segment"] == seg]
        mp = dict(zip(sub["date_clean"].dt.strftime("%Y-%m-%d"), sub["avg_price_per_m2"]))
        datasets.append({
            "label": names.get(seg, seg),
            "data": [round(float(mp[d]), 2) if d in mp else None for d in labels],
        })

    return {"labels": labels, "datasets": datasets, "message": ""}

@app.route("/", methods=["GET", "POST"])
def index():
    result, error = None, None
    form_data = {
        "area_clean": "50", "district": "Hoang Mai", "ward": "unknown", "street": "unknown",
        "property_type": "nha_rieng", "frontage": "4.5", "road_width": "3",
        "floors": "5", "bedroom": "3", "bathroom": "2", "car_access": "1",
        "legal_status": "unknown", "house_direction": "unknown", "interior_status": "unknown",
    }

    if request.method == "POST":
        form_data.update(request.form.to_dict())
        try:
            result = predict_price(request.form)
            save_prediction_log(request.form, result)
        except Exception as e:
            error = str(e)

    trend_data = load_trend_chart_data(result["segment"] if result else None)

    return render_template(
        "dashboard.html",
        result=result,
        error=error,
        form_data=form_data,
        trend_data=json.dumps(trend_data, ensure_ascii=False),
        districts=DISTRICTS,
        property_types=PROPERTY_TYPES,
        legal_status=LEGAL_STATUS,
        house_directions=HOUSE_DIRECTIONS,
        interior_status_options=INTERIOR_STATUS,
    )

if __name__ == "__main__":
    app.run(debug=True)
