# src/backtest_engine.py

import pandas as pd


INITIAL_CAPITAL = 1500.0

START_DATE = "2026-01-01"
END_DATE = "2026-05-01"


def run_backtest(
    signal_path="output/signals_2026_jan_apr.csv",
    trade_log_path="output/trade_log.csv",
    portfolio_path="output/portfolio_history.csv",
):
    df = pd.read_csv(signal_path, parse_dates=["datetime"])
    df = df.set_index("datetime")
    df = df.sort_index()

    df = df[
        (df.index >= START_DATE) &
        (df.index < END_DATE)
    ].copy()

    cash = INITIAL_CAPITAL
    gold_gram = 0.0

    entry_price = None
    entry_time = None
    entry_gold_gram = 0.0
    entry_cost = 0.0

    trades = []
    portfolio_history = []

    for time, row in df.iterrows():
        price = float(row["Sell"])
        signal = row["signal"]

        portfolio_value = cash + (gold_gram * price)

        portfolio_history.append({
            "datetime": time,
            "cash": cash,
            "gold_gram": gold_gram,
            "price": price,
            "portfolio_value": portfolio_value,
            "signal": signal,
        })

        # BUY: ซื้อเมื่อยังไม่มีทอง
        if signal == "BUY" and gold_gram == 0 and cash > 0:
            gold_gram = cash / price

            entry_price = price
            entry_time = time
            entry_gold_gram = gold_gram
            entry_cost = cash

            cash = 0.0

            trades.append({
                "datetime": time,
                "type": "BUY",
                "price": price,
                "gold_gram": gold_gram,
                "cash_after": cash,
                "portfolio_value": portfolio_value,
                "profit": None,
                "return_pct": None,
                "holding_minutes": None,
            })

        # SELL: ขายเมื่อมีทองอยู่
        elif signal == "SELL" and gold_gram > 0:
            sell_value = gold_gram * price
            profit = sell_value - entry_cost
            return_pct = (profit / entry_cost) * 100

            holding_minutes = (
                time - entry_time
            ).total_seconds() / 60

            cash = sell_value
            gold_gram = 0.0

            trades.append({
                "datetime": time,
                "type": "SELL",
                "price": price,
                "gold_gram": entry_gold_gram,
                "cash_after": cash,
                "portfolio_value": cash,
                "profit": profit,
                "return_pct": return_pct,
                "holding_minutes": holding_minutes,
            })

            entry_price = None
            entry_time = None
            entry_gold_gram = 0.0
            entry_cost = 0.0

    # บันทึกสถานะสุดท้าย
    last_price = float(df.iloc[-1]["Sell"])
    final_value = cash + (gold_gram * last_price)

    # ถ้ายังถือทองอยู่ ให้บันทึกเป็น open position
    if gold_gram > 0:
        unrealized_profit = (gold_gram * last_price) - entry_cost
        unrealized_return_pct = (unrealized_profit / entry_cost) * 100

        trades.append({
            "datetime": df.index[-1],
            "type": "OPEN_POSITION",
            "price": last_price,
            "gold_gram": gold_gram,
            "cash_after": cash,
            "portfolio_value": final_value,
            "profit": unrealized_profit,
            "return_pct": unrealized_return_pct,
            "holding_minutes": (
                df.index[-1] - entry_time
            ).total_seconds() / 60,
        })

    trade_log = pd.DataFrame(trades)
    portfolio_df = pd.DataFrame(portfolio_history)

    trade_log.to_csv(trade_log_path, index=False)
    portfolio_df.to_csv(portfolio_path, index=False)

    print(f"Trade log saved to {trade_log_path}")
    print(f"Portfolio history saved to {portfolio_path}")
    print()
    print("Initial capital:", INITIAL_CAPITAL)
    print("Final value:", final_value)
    print("Net profit:", final_value - INITIAL_CAPITAL)
    print()
    print(trade_log.tail(20))

    return trade_log, portfolio_df


if __name__ == "__main__":
    run_backtest()