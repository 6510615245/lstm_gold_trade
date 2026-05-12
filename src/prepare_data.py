# src/prepare_data.py

import pandas as pd
import numpy as np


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


def clean_number(value):
    if pd.isna(value):
        return np.nan
    return float(str(value).replace(",", "").strip())


def parse_thai_date(date_str, time_str):
    """
    แปลงวันที่ พ.ศ. เช่น 1/1/2569 เป็น ค.ศ. 2026
    """
    day, month, year = str(date_str).split("/")
    year = int(year)

    if year > 2400:
        year -= 543

    dt = f"{year}-{int(month):02d}-{int(day):02d} {time_str}"
    return pd.to_datetime(dt)


def load_gold_csv(path):
    df = pd.read_csv(path)

    df["datetime"] = df.apply(
        lambda row: parse_thai_date(row["Date"], row["Time"]),
        axis=1
    )

    numeric_cols = ["Buy", "Sell", "Gold_spot", "THB", "Change"]

    for col in numeric_cols:
        df[col] = df[col].apply(clean_number)

    df = df.sort_values("datetime")
    df = df.set_index("datetime")

    return df


def add_technical_features(df):
    price = df["Sell"]

    # RSI
    window = 14
    delta = price.diff()

    gain = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()

    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))

    # EMA
    df["EMA_10"] = price.ewm(span=10, adjust=False).mean()
    df["EMA_20"] = price.ewm(span=20, adjust=False).mean()

    # MACD
    ema12 = price.ewm(span=12, adjust=False).mean()
    ema26 = price.ewm(span=26, adjust=False).mean()

    df["MACD"] = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # Bollinger Bands
    rolling_mean = price.rolling(window=20).mean()
    rolling_std = price.rolling(window=20).std()

    df["BB_upper"] = rolling_mean + (2 * rolling_std)
    df["BB_lower"] = rolling_mean - (2 * rolling_std)

    return df


def add_time_features(df):
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month

    df["is_songkran"] = df.index.strftime("%m-%d").isin(
        ["04-13", "04-14", "04-15"]
    ).astype(int)

    df["is_newyear"] = df.index.strftime("%m-%d").isin(
        ["01-01"]
    ).astype(int)

    cny_dates = [
        "2022-02-01",
        "2023-01-22",
        "2024-02-10",
        "2025-01-29",
        "2026-02-17",
    ]

    df["is_cny"] = df.index.strftime("%Y-%m-%d").isin(cny_dates).astype(int)

    return df


def prepare_dataset(train_path, test_path):
    train_df = load_gold_csv(train_path)
    test_df = load_gold_csv(test_path)

    full_df = pd.concat([train_df, test_df])
    full_df = full_df.sort_index()

    full_df = add_technical_features(full_df)
    full_df = add_time_features(full_df)

    full_df = full_df.dropna()

    return full_df


if __name__ == "__main__":
    df = prepare_dataset(
        "data/thai_gold_price2022-2025.csv",
        "data/2026.csv"
    )

    df.to_csv("output/prepared_gold_data.csv")

    print("Prepared data saved to output/prepared_gold_data.csv")
    print(df.head())
    print(df.tail())
    print(df[FEATURES].head())