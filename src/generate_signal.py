# src/generate_signal.py

import pandas as pd


BUY_THRESHOLD = 0.002     # คาดว่าขึ้นมากกว่า 0.20%
SELL_THRESHOLD = -0.002  # คาดว่าลงมากกว่า -0.20%


def generate_signal(row):
    """
    แปลง predicted_return เป็นสัญญาณเทรด

    BUY  = โมเดลคาดว่าราคาจะขึ้น
    SELL = โมเดลคาดว่าราคาจะลง
    HOLD = ยังไม่ชัดเจน
    """

    if row["predicted_return"] > BUY_THRESHOLD:
        return "BUY"

    if row["predicted_return"] < SELL_THRESHOLD:
        return "SELL"

    return "HOLD"


def add_signals(
    prediction_path="output/prediction_2026_jan_apr.csv",
    output_path="output/signals_2026_jan_apr.csv",
):
    df = pd.read_csv(prediction_path, parse_dates=["datetime"])
    df = df.set_index("datetime")
    df = df.sort_index()

    df["signal"] = df.apply(generate_signal, axis=1)

    df.to_csv(output_path)

    print(f"Signals saved to {output_path}")
    print(df[["Sell", "predicted_sell", "predicted_return", "signal"]].head(20))
    print()
    print(df["signal"].value_counts())

    return df


if __name__ == "__main__":
    add_signals()