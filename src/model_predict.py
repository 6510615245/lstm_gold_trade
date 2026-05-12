# src/model_predict.py

import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model


FEATURES = [
    "Sell",
    "Gold_spot",
    "THB",
    "RSI",
    "EMA_10",
    "EMA_20",
    "MACD",
    "MACD_signal",
    "BB_upper",
    "BB_lower",
    "is_songkran",
    "is_newyear",
    "is_cny",
]

WINDOW_SIZE = 48


def time_series_split(df):
    """
    แยกข้อมูลแบบ Time-Series เพื่อไม่ให้โมเดลเห็นอนาคต

    Train      = ก่อนปี 2025
    Validation = ปี 2025
    Test       = Jan-Apr 2026
    """

    train_df = df[df.index < "2025-01-01"].copy()

    val_df = df[
        (df.index >= "2025-01-01") &
        (df.index < "2026-01-01")
    ].copy()

    test_df = df[
        (df.index >= "2026-01-01") &
        (df.index < "2026-05-01")
    ].copy()

    return train_df, val_df, test_df


def create_lstm_windows(scaled_data, index, window_size=WINDOW_SIZE):
    """
    สร้าง sequence สำหรับ LSTM
    ใช้ข้อมูลย้อนหลัง 48 แถว เพื่อทำนายราคาถัดไป
    """

    X = []
    prediction_times = []

    for i in range(window_size, len(scaled_data)):
        X.append(scaled_data[i - window_size:i])
        prediction_times.append(index[i])

    return np.array(X), prediction_times


def inverse_sell_price(pred_scaled, scaler):
    """
    โมเดลทำนายค่า scaled price
    จึงต้องแปลงกลับเป็นราคาทองจริง

    หมายเหตุ:
    Sell อยู่ feature index = 0
    """

    dummy = np.zeros((len(pred_scaled), len(FEATURES)))
    dummy[:, 0] = pred_scaled.reshape(-1)

    inversed = scaler.inverse_transform(dummy)

    return inversed[:, 0]


def predict_test_period(
    prepared_data_path="output/prepared_gold_data.csv",
    model_path="models/thai_gold_lstm.keras",
    scaler_path="models/scaler.pkl",
):
    df = pd.read_csv(prepared_data_path, parse_dates=["datetime"])
    df = df.set_index("datetime")
    df = df.sort_index()

    train_df, val_df, test_df = time_series_split(df)

    print("Train:", train_df.index.min(), "to", train_df.index.max(), len(train_df))
    print("Validation:", val_df.index.min(), "to", val_df.index.max(), len(val_df))
    print("Test:", test_df.index.min(), "to", test_df.index.max(), len(test_df))

    scaler = joblib.load(scaler_path)
    model = load_model(model_path)

    # สำคัญ:
    # ต้องใช้ข้อมูลก่อนหน้า test ด้วย เพื่อสร้าง window 48 แถวแรกของ Jan 2026
    backtest_source = pd.concat([
        train_df,
        val_df,
        test_df
    ]).sort_index()

    feature_data = backtest_source[FEATURES].copy()

    scaled_data = scaler.transform(feature_data)

    X, prediction_times = create_lstm_windows(
        scaled_data,
        backtest_source.index,
        WINDOW_SIZE
    )

    pred_scaled = model.predict(X, verbose=0)

    predicted_sell = inverse_sell_price(pred_scaled, scaler)

    pred_df = pd.DataFrame({
        "datetime": prediction_times,
        "predicted_sell": predicted_sell,
    })

    pred_df = pred_df.set_index("datetime")

    result = test_df.join(pred_df, how="inner")

    result = result[
        (result.index >= "2026-01-01") &
        (result.index < "2026-05-01")
    ].copy()

    result["predicted_return"] = (
        result["predicted_sell"] - result["Sell"]
    ) / result["Sell"]

    result.to_csv("output/prediction_2026_jan_apr.csv")

    print("Prediction saved to output/prediction_2026_jan_apr.csv")
    print(result[["Sell", "predicted_sell", "predicted_return"]].head())
    print(result[["Sell", "predicted_sell", "predicted_return"]].tail())

    return result


if __name__ == "__main__":
    predict_test_period()