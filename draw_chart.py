import os
# pyrefly: ignore [missing-import]
import numpy as np
import pandas as pd
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
DATA_FILE = "Data/hanoi_realestate_merged_clean.csv"
RESULT_FILE = "Data/model_results_segmented_hybrid.csv"
PRED_FILE = "Data/test_predictions_segmented_hybrid.csv"

OUTPUT_DIR = "charts_final"
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["axes.grid"] = True

def save_chart(filename):
    path = os.path.join(OUTPUT_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Đã lưu: {path}")


def load_main_data():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"Không tìm thấy file: {DATA_FILE}")

    df = pd.read_csv(DATA_FILE)

    df["date_clean"] = pd.to_datetime(df["date_clean"], errors="coerce")
    df = df.dropna(subset=["date_clean", "price_clean", "area_clean", "price_per_m2"])
    df["price_billion"] = df["price_clean"] / 1000

    return df

def chart_1_histogram_price(df):
    plt.figure(figsize=(10, 6))
    plt.hist(df["price_billion"], bins=50)
    plt.title("Phân phối giá bất động sản", fontsize=14, fontweight="bold")
    plt.xlabel("Giá nhà (tỷ VNĐ)")
    plt.ylabel("Số lượng mẫu")

    save_chart("1_histogram_price.png")

def chart_2_scatter_area_price(df):
    plt.figure(figsize=(10, 6))
    plt.scatter(df["area_clean"], df["price_billion"], alpha=0.5)

    plt.title("Mối quan hệ giữa diện tích và giá nhà", fontsize=14, fontweight="bold")
    plt.xlabel("Diện tích (m²)")
    plt.ylabel("Giá nhà (tỷ VNĐ)")

    save_chart("2_scatter_area_price.png")

def chart_3_boxplot_district(df):
    top_districts = df["district"].value_counts().head(12).index
    plot_df = df[df["district"].isin(top_districts)].copy()

    plt.figure(figsize=(14, 7))
    plot_df.boxplot(column="price_billion", by="district", rot=45)

    plt.title("Phân bố giá nhà theo quận/huyện", fontsize=14, fontweight="bold")
    plt.suptitle("")
    plt.xlabel("Quận/Huyện")
    plt.ylabel("Giá nhà (tỷ VNĐ)")

    save_chart("3_boxplot_district.png")

def chart_4_heatmap_corr(df):
    numeric_cols = [
        "price_clean",
        "area_clean",
        "price_per_m2",
        "bedroom",
        "bathroom",
        "floors",
        "frontage",
        "road_width",
        "car_access"
    ]

    numeric_cols = [col for col in numeric_cols if col in df.columns]
    corr = df[numeric_cols].corr(numeric_only=True)

    plt.figure(figsize=(10, 8))
    im = plt.imshow(corr.values)
    plt.colorbar(im)

    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr.index)), corr.index)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            value = corr.iloc[i, j]
            if not np.isnan(value):
                plt.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8)

    plt.title("Ma trận tương quan giữa các biến số", fontsize=14, fontweight="bold")

    save_chart("4_heatmap_corr.png")

def chart_5_descriptive_statistics(df):
    df_stats = df.copy()
    df_stats["price_billion"] = df_stats["price_clean"] / 1000

    cols = [
        "price_billion",
        "area_clean",
        "price_per_m2",
        "bedroom",
        "bathroom",
        "floors",
        "frontage",
        "road_width"
    ]

    cols = [col for col in cols if col in df_stats.columns]

    stats = df_stats[cols].describe().round(2)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis("off")

    table = ax.table(
        cellText=stats.values,
        rowLabels=stats.index,
        colLabels=stats.columns,
        loc="center",
        cellLoc="center"
    )

    table.auto_set_font_size(False)
    
    table.set_fontsize(12) 
    
    table.scale(1.0, 2.2)

    plt.title("Bảng thống kê mô tả dữ liệu", fontsize=16, fontweight="bold", pad=20)

    save_chart("5_thong_ke_mo_ta_data.png")

def chart_6_lstm_trend(df):
    daily = (
        df.groupby(["date_clean", "segment"], as_index=False)
        .agg(avg_price_per_m2=("price_per_m2", "mean"))
        .sort_values("date_clean")
    )

    plt.figure(figsize=(14, 7))

    for segment in daily["segment"].unique():
        sub = daily[daily["segment"] == segment]
        plt.plot(
            sub["date_clean"],
            sub["avg_price_per_m2"],
            marker="o",
            label=segment
        )

    plt.title(
        "Xu hướng giá trung bình/m² theo thời gian",
        fontsize=14,
        fontweight="bold"
    )
    plt.xlabel("Thời gian")
    plt.ylabel("Giá trung bình/m² (triệu VNĐ/m²)")
    plt.xticks(rotation=30)
    plt.legend()

    save_chart("6_bieu_do_xu_huong_lstm.png")

def chart_7_rmse_comparison():
    if not os.path.exists(RESULT_FILE):
        print(f"Không tìm thấy file: {RESULT_FILE}")
        return

    result_df = pd.read_csv(RESULT_FILE)

    test_all = result_df[result_df["segment"] == "test_all"].copy()

    if test_all.empty:
        print("Không có dữ liệu test_all trong file kết quả.")
        return
    test_all["RMSE_billion"] = test_all["RMSE"] / 1000

    plt.figure(figsize=(11, 6))
    plt.bar(test_all["model"], test_all["RMSE_billion"])

    plt.title("So sánh RMSE giữa các mô hình", fontsize=14, fontweight="bold")
    plt.xlabel("Mô hình")
    plt.ylabel("RMSE (tỷ VNĐ)")
    plt.xticks(rotation=30, ha="right")

    for i, value in enumerate(test_all["RMSE_billion"]):
        plt.text(i, value, f"{value:.1f}", ha="center", va="bottom")

    save_chart("7_so_sanh_rmse_model.png")

def chart_8_actual_vs_predicted():
    if not os.path.exists(PRED_FILE):
        print(f"Không tìm thấy file: {PRED_FILE}")
        return

    pred_df = pd.read_csv(PRED_FILE)

    if "price_clean" not in pred_df.columns or "pred_hybrid" not in pred_df.columns:
        print("File prediction thiếu cột price_clean hoặc pred_hybrid.")
        return

    actual = pred_df["price_clean"] / 1000
    predicted = pred_df["pred_hybrid"] / 1000

    plt.figure(figsize=(8, 8))
    plt.scatter(actual, predicted, alpha=0.5)

    min_value = min(actual.min(), predicted.min())
    max_value = max(actual.max(), predicted.max())
    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--",
        label="Đường dự báo lý tưởng"
    )

    plt.title("So sánh giá thực tế và giá dự báo Hybrid", fontsize=14, fontweight="bold")
    plt.xlabel("Giá thực tế (tỷ VNĐ)")
    plt.ylabel("Giá dự báo Hybrid (tỷ VNĐ)")
    plt.legend()

    save_chart("8_actual_vs_predicted_hybrid.png")

def main():
    print("Đang đọc dữ liệu...")
    df = load_main_data()
    print(f"Số dòng dữ liệu: {len(df):,}")
    print("\nĐang vẽ 8 biểu đồ...")
    chart_1_histogram_price(df)
    chart_2_scatter_area_price(df)
    chart_3_boxplot_district(df)
    chart_4_heatmap_corr(df)
    chart_5_descriptive_statistics(df)
    chart_6_lstm_trend(df)
    chart_7_rmse_comparison()
    chart_8_actual_vs_predicted()
    print("\nHOÀN TẤT!")
    print(f"Tất cả ảnh nằm trong thư mục: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()