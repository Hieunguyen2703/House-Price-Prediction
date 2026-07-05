import os
import random
import warnings
from typing import Dict, Tuple
# pyrefly: ignore [missing-import]
import joblib
# pyrefly: ignore [missing-import]
import numpy as np
import pandas as pd
import tensorflow as tf
# pyrefly: ignore [missing-import]
import xgboost as xgb

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

SEED = 42
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)
warnings.filterwarnings("ignore")

INPUT_FILE = "Data/hanoi_realestate_merged_clean.csv"
OUTPUT_DIR = "models_segmented"
RESULT_FILE = "Data/model_results_segmented_hybrid.csv"
PRED_FILE = "Data/test_predictions_segmented_hybrid.csv"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs("Data", exist_ok=True)

SEGMENTS = [
    "low_under_5b",
    "mid_5_10b",
    "upper_10_20b",
    "high_20_50b",
    "luxury_over_50b"
]

LSTM_SEQ_LEN = 3


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def mape(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def evaluate(name, y_true, y_pred, segment="all"):
    return {
        "model": name,
        "segment": segment,
        "samples": len(y_true),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
        "R2": r2_score(y_true, y_pred) if len(y_true) > 1 else np.nan,
    }

def load_data():
    print("Đang đọc dữ liệu:", INPUT_FILE)
    df = pd.read_csv(INPUT_FILE)

    df["date_clean"] = pd.to_datetime(df["date_clean"], errors="coerce")
    before = len(df)
    df = df.dropna(subset=["date_clean", "price_clean", "area_clean", "price_per_m2", "segment"])
    print(f"Bỏ dòng date/price/area lỗi: {before:,} -> {len(df):,}")

    df = df[(df["price_clean"] >= 500) & (df["price_clean"] <= 100000)]
    df = df[(df["area_clean"] >= 10) & (df["area_clean"] <= 1000)]
    df = df[(df["price_per_m2"] >= 5) & (df["price_per_m2"] <= 1000)]

    categorical_cols = [
        "source", "district", "ward", "street", "property_type",
        "segment", "legal_status", "house_direction"
    ]
    for c in categorical_cols:
        if c not in df.columns:
            df[c] = "unknown"
        df[c] = df[c].fillna("unknown").astype(str)

    numeric_cols = [
        "area_clean", "bedroom", "bathroom", "floors",
        "frontage", "road_width", "car_access"
    ]
    for c in numeric_cols:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["month"] = df["date_clean"].dt.month
    df["day"] = df["date_clean"].dt.day
    df["dayofweek"] = df["date_clean"].dt.dayofweek

    df = df.sort_values("date_clean").reset_index(drop=True)
    print("Dữ liệu cuối:", len(df))
    print("Số ngày:", df["date_clean"].nunique())
    print("Theo phân khúc:")
    print(df["segment"].value_counts())
    return df

def time_split(df):
    n = len(df)
    i1 = int(n * 0.70)
    i2 = int(n * 0.85)

    train_df = df.iloc[:i1].copy()
    val_df = df.iloc[i1:i2].copy()
    test_df = df.iloc[i2:].copy()

    print(f"Split: train={len(train_df):,} | val={len(val_df):,} | test={len(test_df):,}")
    return train_df, val_df, test_df

def build_preprocessor():
    numeric_features = [
        "area_clean", "bedroom", "bathroom", "floors",
        "frontage", "road_width", "car_access",
        "month", "day", "dayofweek"
    ]

    categorical_features = [
        "source", "district", "ward", "street",
        "property_type", "legal_status", "house_direction", "interior_status"
    ]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    return preprocessor, numeric_features, categorical_features

def train_xgb_global(train_df, val_df, test_df):
    print("\nTrain XGBoost GLOBAL")
    preprocessor, num_cols, cat_cols = build_preprocessor()
    feature_cols = num_cols + cat_cols

    X_train = train_df[feature_cols]
    y_train = np.log1p(train_df["price_clean"])

    X_val = val_df[feature_cols]
    y_val = val_df["price_clean"]

    X_test = test_df[feature_cols]
    y_test = test_df["price_clean"]

    model = xgb.XGBRegressor(
        n_estimators=600,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="reg:squarederror",
        random_state=SEED,
        n_jobs=-1
    )

    pipe = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model)
    ])

    pipe.fit(X_train, y_train)

    val_pred = np.expm1(pipe.predict(X_val))
    test_pred = np.expm1(pipe.predict(X_test))

    joblib.dump(pipe, f"{OUTPUT_DIR}/xgb_global.pkl")

    return pipe, val_pred, test_pred


def train_xgb_segmented(train_df, val_df, test_df):
    print("\nTrain XGBoost THEO PHÂN KHÚC")
    models = {}
    val_pred = pd.Series(index=val_df.index, dtype=float)
    test_pred = pd.Series(index=test_df.index, dtype=float)

    global_model, _, _ = train_xgb_global(train_df, val_df, test_df)

    preprocessor_template, num_cols, cat_cols = build_preprocessor()
    feature_cols = num_cols + cat_cols

    for seg in SEGMENTS:
        seg_train = train_df[train_df["segment"] == seg].copy()
        seg_val = val_df[val_df["segment"] == seg].copy()
        seg_test = test_df[test_df["segment"] == seg].copy()

        print(f"Segment {seg}: train={len(seg_train)}, val={len(seg_val)}, test={len(seg_test)}")

        if len(seg_train) < 100:
            print(f" Bỏ qua model riêng {seg} vì quá ít dữ liệu, dùng global model.")
            if len(seg_val):
                val_pred.loc[seg_val.index] = np.expm1(global_model.predict(seg_val[feature_cols]))
            if len(seg_test):
                test_pred.loc[seg_test.index] = np.expm1(global_model.predict(seg_test[feature_cols]))
            continue

        preprocessor, _, _ = build_preprocessor()
        model = xgb.XGBRegressor(
            n_estimators=700,
            learning_rate=0.03,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            random_state=SEED,
            n_jobs=-1
        )

        pipe = Pipeline(steps=[
            ("preprocess", preprocessor),
            ("model", model)
        ])

        pipe.fit(seg_train[feature_cols], np.log1p(seg_train["price_clean"]))
        models[seg] = pipe
        joblib.dump(pipe, f"{OUTPUT_DIR}/xgb_{seg}.pkl")

        if len(seg_val):
            val_pred.loc[seg_val.index] = np.expm1(pipe.predict(seg_val[feature_cols]))
        if len(seg_test):
            test_pred.loc[seg_test.index] = np.expm1(pipe.predict(seg_test[feature_cols]))

    missing_val = val_pred.isna()
    missing_test = test_pred.isna()
    if missing_val.any():
        val_pred.loc[missing_val] = np.expm1(global_model.predict(val_df.loc[missing_val, feature_cols]))
    if missing_test.any():
        test_pred.loc[missing_test] = np.expm1(global_model.predict(test_df.loc[missing_test, feature_cols]))

    return models, val_pred.values, test_pred.values, global_model

def build_lstm_sequences(values, seq_len):
    X, y = [], []
    for i in range(seq_len, len(values)):
        X.append(values[i-seq_len:i])
        y.append(values[i])
    return np.array(X), np.array(y)

def train_lstm_trend(df):
    print("\nTrain LSTM TREND")
    factors = {}
    lstm_info = []

    daily = (
        df.groupby(["date_clean", "segment"], as_index=False)
          .agg(avg_price_per_m2=("price_per_m2", "mean"), count=("price_per_m2", "size"))
          .sort_values(["segment", "date_clean"])
    )

    for seg in SEGMENTS:
        s = daily[daily["segment"] == seg].copy()
        s = s.sort_values("date_clean")

        if s.empty or s["date_clean"].nunique() < LSTM_SEQ_LEN + 2:
            factors[seg] = 1.0
            lstm_info.append({"segment": seg, "days": len(s), "trend_factor": 1.0, "note": "not_enough_days"})
            continue

        date_range = pd.date_range(s["date_clean"].min(), s["date_clean"].max(), freq="D")
        s = s.set_index("date_clean").reindex(date_range)
        s["avg_price_per_m2"] = s["avg_price_per_m2"].interpolate().ffill().bfill()

        values = s["avg_price_per_m2"].values.astype(float).reshape(-1, 1)

        scaler = StandardScaler()
        scaled = scaler.fit_transform(values).flatten()

        X, y = build_lstm_sequences(scaled, LSTM_SEQ_LEN)

        if len(X) < 5:
            factors[seg] = 1.0
            lstm_info.append({"segment": seg, "days": len(s), "trend_factor": 1.0, "note": "too_short"})
            continue

        X = X.reshape((X.shape[0], X.shape[1], 1))

        tf.keras.backend.clear_session()
        model = Sequential([
            Input(shape=(LSTM_SEQ_LEN, 1)),
            LSTM(32, return_sequences=False),
            Dropout(0.15),
            Dense(16, activation="relu"),
            Dense(1)
        ])

        model.compile(optimizer=Adam(learning_rate=0.005), loss="mse")

        es = EarlyStopping(monitor="loss", patience=10, restore_best_weights=True)
        model.fit(X, y, epochs=100, batch_size=4, verbose=0, callbacks=[es])

        last_seq = scaled[-LSTM_SEQ_LEN:].reshape(1, LSTM_SEQ_LEN, 1)
        next_scaled = model.predict(last_seq, verbose=0).flatten()[0]
        next_ppm = scaler.inverse_transform([[next_scaled]])[0, 0]
        last_ppm = values[-1, 0]

        if last_ppm <= 0 or np.isnan(next_ppm):
            factor = 1.0
        else:
            factor = float(next_ppm / last_ppm)

        factor = float(np.clip(factor, 0.90, 1.05))
        factors[seg] = factor

        model.save(f"{OUTPUT_DIR}/lstm_trend_{seg}.keras")
        joblib.dump(scaler, f"{OUTPUT_DIR}/lstm_scaler_{seg}.pkl")

        lstm_info.append({
            "segment": seg,
            "days": len(s),
            "last_avg_price_per_m2": last_ppm,
            "pred_next_avg_price_per_m2": next_ppm,
            "trend_factor": factor,
            "note": "ok"
        })

        print(f"Segment {seg}: days={len(s)}, factor={factor:.4f}")

    pd.DataFrame(lstm_info).to_csv(f"{OUTPUT_DIR}/lstm_trend_info.csv", index=False, encoding="utf-8-sig")
    joblib.dump(factors, f"{OUTPUT_DIR}/lstm_trend_factors.pkl")
    return factors

def apply_hybrid(xgb_pred, df_part, factors):
    factors_arr = df_part["segment"].map(factors).fillna(1.0).values
    return xgb_pred * factors_arr

def main():
    df = load_data()
    train_df, val_df, test_df = time_split(df)
    results = []

    global_model, val_pred_global, test_pred_global = train_xgb_global(train_df, val_df, test_df)
    results.append(evaluate("XGBoost_global", val_df["price_clean"], val_pred_global, "validation_all"))
    results.append(evaluate("XGBoost_global", test_df["price_clean"], test_pred_global, "test_all"))

    seg_models, val_pred_seg, test_pred_seg, fallback_global = train_xgb_segmented(train_df, val_df, test_df)
    results.append(evaluate("XGBoost_segmented", val_df["price_clean"], val_pred_seg, "validation_all"))
    results.append(evaluate("XGBoost_segmented", test_df["price_clean"], test_pred_seg, "test_all"))

    factors = train_lstm_trend(train_df)

    seg_median_ppm = train_df.groupby("segment")["price_per_m2"].median().to_dict()
    test_lstm_price = []
    for _, row in test_df.iterrows():
        ppm = seg_median_ppm.get(row["segment"], train_df["price_per_m2"].median())
        factor = factors.get(row["segment"], 1.0)
        test_lstm_price.append(ppm * factor * row["area_clean"])
    test_lstm_price = np.array(test_lstm_price)
    results.append(evaluate("LSTM_trend_baseline", test_df["price_clean"], test_lstm_price, "test_all"))

    val_pred_hybrid = apply_hybrid(val_pred_seg, val_df, factors)
    test_pred_hybrid = apply_hybrid(test_pred_seg, test_df, factors)

    results.append(evaluate("Hybrid_XGB_segmented_LSTM", val_df["price_clean"], val_pred_hybrid, "validation_all"))
    results.append(evaluate("Hybrid_XGB_segmented_LSTM", test_df["price_clean"], test_pred_hybrid, "test_all"))

    for seg in SEGMENTS:
        mask = test_df["segment"] == seg
        if mask.sum() > 0:
            results.append(evaluate("XGBoost_segmented", test_df.loc[mask, "price_clean"], test_pred_seg[mask.values], f"test_{seg}"))
            results.append(evaluate("Hybrid_XGB_segmented_LSTM", test_df.loc[mask, "price_clean"], test_pred_hybrid[mask.values], f"test_{seg}"))

    result_df = pd.DataFrame(results)
    result_df.to_csv(RESULT_FILE, index=False, encoding="utf-8-sig")

    pred_df = test_df[[
        "source", "district", "property_type", "segment", "date_clean",
        "price_clean", "area_clean", "price_per_m2", "title", "link"
    ]].copy()
    pred_df["pred_xgb_global"] = test_pred_global
    pred_df["pred_xgb_segmented"] = test_pred_seg
    pred_df["pred_lstm_baseline"] = test_lstm_price
    pred_df["pred_hybrid"] = test_pred_hybrid
    pred_df["abs_error_hybrid"] = np.abs(pred_df["price_clean"] - pred_df["pred_hybrid"])
    pred_df.to_csv(PRED_FILE, index=False, encoding="utf-8-sig")

    print("\n KẾT QUẢ DẠNG BẢNG")
    print(result_df)

    def print_metric_row(title, row):
        mae = row["MAE"]
        rmse_v = row["RMSE"]
        mape_v = row["MAPE"]
        r2_v = row["R2"]

        print(f"{title}")
        print(f"  RMSE : {rmse_v:>10,.0f} triệu  (~{rmse_v/1000:.1f} tỷ)")
        print(f"  MAE  : {mae:>10,.0f} triệu  (~{mae/1000:.1f} tỷ)")
        print(f"  MAPE : {mape_v:>9.1f}%")
        print(f"  R²   : {r2_v:>10.4f}\n")

    print("\nKẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST")

    for model_name, display_name in [
        ("XGBoost_global", "XGBoost Global - train chung toàn bộ dữ liệu"),
        ("XGBoost_segmented", "XGBoost Segmented - train riêng theo phân khúc"),
        ("LSTM_trend_baseline", "LSTM Trend Baseline - dự báo xu hướng giá/m²"),
        ("Hybrid_XGB_segmented_LSTM", "Hybrid XGBoost–LSTM"),
    ]:
        row = result_df[(result_df["model"] == model_name) & (result_df["segment"] == "test_all")]
        if len(row) > 0:
            print_metric_row(display_name, row.iloc[0])

    print("\n KẾT QUẢ THEO TỪNG PHÂN KHÚC GIÁ")

    segment_names = {
    "test_low_under_5b": "Dưới 5 tỷ",
    "test_mid_5_10b": "Từ 5–10 tỷ",
    "test_upper_10_20b": "Từ 10–20 tỷ",
    "test_high_20_50b": "Từ 20–50 tỷ",
    "test_luxury_over_50b": "Trên 50 tỷ",
}

    for seg_key, seg_title in segment_names.items():
        print(f"  Phân khúc {seg_title}")
        for model_name, display_name in [
            ("XGBoost_segmented", "XGBoost Segmented"),
            ("Hybrid_XGB_segmented_LSTM", "Hybrid XGBoost–LSTM"),
        ]:
            row = result_df[(result_df["model"] == model_name) & (result_df["segment"] == seg_key)]
            if len(row) > 0:
                print_metric_row(display_name, row.iloc[0])

    print("\n HỆ SỐ XU HƯỚNG LSTM")
    for seg, factor in factors.items():
        percent = (factor - 1) * 100
        direction = "tăng" if percent > 0 else "giảm" if percent < 0 else "giữ nguyên"
        print(f"{seg}: factor={factor:.4f} → xu hướng {direction} {abs(percent):.2f}%")

    print("\nĐã lưu:")
    print(" -", RESULT_FILE)
    print(" -", PRED_FILE)
    print(" -", OUTPUT_DIR)

if __name__ == "__main__":
    main()
