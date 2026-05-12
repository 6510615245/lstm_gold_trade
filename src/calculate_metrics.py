# src/calculate_metrics.py

import numpy as np
import pandas as pd


INITIAL_CAPITAL = 1500.0


def safe_divide(a, b):
    if b == 0 or pd.isna(b):
        return 0
    return a / b


def calculate_sharpe_ratio(portfolio_df):

    portfolio_df = portfolio_df.copy()

    if len(portfolio_df) < 2:
        return 0

    portfolio_df["datetime"] = pd.to_datetime(
        portfolio_df["datetime"]
    )

    portfolio_df = portfolio_df.sort_values("datetime")

    returns = portfolio_df["portfolio_value"].pct_change().dropna()

    if len(returns) == 0:
        return 0

    if returns.std() == 0:
        return 0

    sharpe = returns.mean() / returns.std()

    return sharpe


def calculate_trade_annualized_return(row):

    return_pct = row.get("return_pct", np.nan)
    holding_minutes = row.get("holding_minutes", np.nan)

    if pd.isna(return_pct):
        return np.nan

    if pd.isna(holding_minutes):
        return np.nan

    if holding_minutes <= 0:
        return np.nan

    days_held = holding_minutes / (60 * 24)

    if days_held <= 0:
        return np.nan

    trade_return = return_pct / 100

    annualized_return = (
        ((1 + trade_return) ** (365 / days_held)) - 1
    ) * 100

    return annualized_return


def calculate_capital_days_per_year(row):

    profit = row.get("profit", np.nan)
    cash_after = row.get("cash_after", np.nan)
    holding_minutes = row.get("holding_minutes", np.nan)

    if pd.isna(profit):
        return np.nan

    if pd.isna(cash_after):
        return np.nan

    if pd.isna(holding_minutes):
        return np.nan

    days_held = holding_minutes / (60 * 24)

    capital_used = cash_after - profit

    if capital_used <= 0:
        return np.nan

    return capital_used * days_held / 365


def enrich_closed_trades(closed_trades):

    closed_trades = closed_trades.copy()

    if len(closed_trades) == 0:
        closed_trades["annualized_return_pct"] = []
        closed_trades["capital_days_per_year"] = []
        return closed_trades

    closed_trades["annualized_return_pct"] = closed_trades.apply(
        calculate_trade_annualized_return,
        axis=1,
    )

    closed_trades["capital_days_per_year"] = closed_trades.apply(
        calculate_capital_days_per_year,
        axis=1,
    )

    return closed_trades


def calculate_metrics_for_period(
    trade_log,
    portfolio_df,
    start_date,
    end_date,
    period_name,
):

    trade_log = trade_log.copy()
    portfolio_df = portfolio_df.copy()

    trade_log["datetime"] = pd.to_datetime(
        trade_log["datetime"]
    )

    portfolio_df["datetime"] = pd.to_datetime(
        portfolio_df["datetime"]
    )

    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)

    period_trades = trade_log[
        (trade_log["datetime"] >= start_date)
        & (trade_log["datetime"] < end_date)
    ].copy()

    period_portfolio = portfolio_df[
        (portfolio_df["datetime"] >= start_date)
        & (portfolio_df["datetime"] < end_date)
    ].copy()

    closed_trades = period_trades[
        period_trades["type"] == "SELL"
    ].copy()

    open_trades = period_trades[
        period_trades["type"] == "OPEN_POSITION"
    ].copy()

    closed_trades = enrich_closed_trades(closed_trades)

    profits = closed_trades["profit"].dropna()

    wins = profits[profits > 0]
    losses = profits[profits < 0]

    total_closed_trade = len(closed_trades)

    total_win_trade = len(wins)
    total_loss_trade = len(losses)

    total_profit = profits.sum() if len(profits) > 0 else 0

    win_rate = (
        safe_divide(
            total_win_trade,
            total_closed_trade
        ) * 100
    )

    average_win = wins.mean() if len(wins) > 0 else 0

    average_loss = (
        losses.mean() if len(losses) > 0 else 0
    )

    expectancy = (
        safe_divide(
            total_win_trade,
            total_closed_trade
        ) * average_win
        +
        safe_divide(
            total_loss_trade,
            total_closed_trade
        ) * average_loss
    )

    unrealized_pl = (
        open_trades["profit"].sum()
        if len(open_trades) > 0
        else 0
    )

    if len(closed_trades) > 0:

        best_annualized = (
            closed_trades[
                "annualized_return_pct"
            ].max()
        )

        worst_annualized = (
            closed_trades[
                "annualized_return_pct"
            ].min()
        )

        median_annualized = (
            closed_trades[
                "annualized_return_pct"
            ].median()
        )

        top_10_annualized = (
            closed_trades[
                "annualized_return_pct"
            ].quantile(0.90)
        )

        bottom_10_annualized = (
            closed_trades[
                "annualized_return_pct"
            ].quantile(0.10)
        )

        avg_capital_year = (
            closed_trades[
                "capital_days_per_year"
            ].sum()
        )

    else:

        best_annualized = 0
        worst_annualized = 0
        median_annualized = 0
        top_10_annualized = 0
        bottom_10_annualized = 0
        avg_capital_year = 0

    if len(period_portfolio) > 0:

        start_value = period_portfolio.iloc[0][
            "portfolio_value"
        ]

        end_value = period_portfolio.iloc[-1][
            "portfolio_value"
        ]

        total_return_pct = (
            safe_divide(
                end_value - start_value,
                start_value
            ) * 100
        )

    else:

        start_value = 0
        end_value = 0
        total_return_pct = 0

    sharpe_ratio = calculate_sharpe_ratio(
        period_portfolio
    )

    metrics = {
        "Month": period_name,
        "Start Portfolio Value": round(start_value, 2),
        "End Portfolio Value": round(end_value, 2),
        "Total Closed Trade": total_closed_trade,
        "Win Rate (%)": round(win_rate, 2),
        "Total Profit (THB)": round(total_profit, 2),
        "Unrealized P/L (Open Deals)": round(unrealized_pl, 2),
        "Average Win (THB)": round(average_win, 2),
        "Average Loss (THB)": round(average_loss, 2),
        "Expectancy per Trade (THB)": round(expectancy, 2),
        "Best Annualized Trade (%)": round(best_annualized, 2),
        "Worst Annualized Trade (%)": round(worst_annualized, 2),
        "Median Annualized Trade (%)": round(median_annualized, 2),
        "Top 10% Annualized Trade": round(top_10_annualized, 2),
        "Bottom 10% Annualized Trade": round(bottom_10_annualized, 2),
        "Avg Capital/Year (THB/Year)": round(avg_capital_year, 2),
        "Total Return (%)": round(total_return_pct, 2),
        "Sharpe Ratio": round(sharpe_ratio, 4),
    }

    return metrics, closed_trades


def print_metrics(metrics):

    print("\n" + "=" * 70)
    print(f"BACKTEST SUMMARY : {metrics['Month']}")
    print("=" * 70)

    print(f"{'Total Closed Trade':35}: {metrics['Total Closed Trade']}")
    print(f"{'Win Rate (%)':35}: {metrics['Win Rate (%)']}")
    print(f"{'Total Profit (THB)':35}: {metrics['Total Profit (THB)']}")
    print(f"{'Unrealized P/L (Open Deals)':35}: {metrics['Unrealized P/L (Open Deals)']}")
    print(f"{'Average Win (THB)':35}: {metrics['Average Win (THB)']}")
    print(f"{'Average Loss (THB)':35}: {metrics['Average Loss (THB)']}")
    print(f"{'Expectancy per Trade (THB)':35}: {metrics['Expectancy per Trade (THB)']}")
    print(f"{'Best Annualized Trade (%)':35}: {metrics['Best Annualized Trade (%)']}")
    print(f"{'Worst Annualized Trade (%)':35}: {metrics['Worst Annualized Trade (%)']}")
    print(f"{'Median Annualized Trade (%)':35}: {metrics['Median Annualized Trade (%)']}")
    print(f"{'Top 10% Annualized Trade':35}: {metrics['Top 10% Annualized Trade']}")
    print(f"{'Bottom 10% Annualized Trade':35}: {metrics['Bottom 10% Annualized Trade']}")
    print(f"{'Avg Capital/Year (THB/Year)':35}: {metrics['Avg Capital/Year (THB/Year)']}")
    print(f"{'Total Return (%)':35}: {metrics['Total Return (%)']}")
    print(f"{'Sharpe Ratio':35}: {metrics['Sharpe Ratio']}")


def calculate_all_metrics(
    trade_log_path="output/trade_log.csv",
    portfolio_path="output/portfolio_history.csv",
):

    trade_log = pd.read_csv(trade_log_path)
    portfolio_df = pd.read_csv(portfolio_path)

    periods = [
        ("jan_2026", "2026-01-01", "2026-02-01"),
        ("feb_2026", "2026-02-01", "2026-03-01"),
        ("mar_2026", "2026-03-01", "2026-04-01"),
        ("apr_2026", "2026-04-01", "2026-05-01"),
        ("all_2026_jan_apr", "2026-01-01", "2026-05-01"),
    ]

    results = []
    all_closed_trades = []

    for name, start, end in periods:

        metrics, closed_trades = (
            calculate_metrics_for_period(
                trade_log,
                portfolio_df,
                start,
                end,
                name,
            )
        )

        results.append(metrics)

        closed_trades = closed_trades.copy()
        closed_trades["period"] = name

        all_closed_trades.append(
            closed_trades
        )

        print_metrics(metrics)

    summary_df = pd.DataFrame(results)

    if len(all_closed_trades) > 0:

        closed_trade_df = pd.concat(
            all_closed_trades,
            ignore_index=True,
        )

    else:

        closed_trade_df = pd.DataFrame()

    summary_df.to_csv(
        "output/backtest_summary.csv",
        index=False,
    )

    closed_trade_df.to_csv(
        "output/closed_trades_with_metrics.csv",
        index=False,
    )

    try:

        with pd.ExcelWriter(
            "output/backtest_summary.xlsx"
        ) as writer:

            summary_df.to_excel(
                writer,
                sheet_name="summary",
                index=False,
            )

            trade_log.to_excel(
                writer,
                sheet_name="trade_log",
                index=False,
            )

            portfolio_df.to_excel(
                writer,
                sheet_name="portfolio_history",
                index=False,
            )

            closed_trade_df.to_excel(
                writer,
                sheet_name="closed_trades_metrics",
                index=False,
            )

        print("\nSaved Excel:")
        print("output/backtest_summary.xlsx")

    except ModuleNotFoundError:

        print("\nติดตั้ง openpyxl ก่อน")
        print("pip install openpyxl")

    print("\nSaved CSV:")
    print("output/backtest_summary.csv")
    print("output/closed_trades_with_metrics.csv")

    return summary_df


if __name__ == "__main__":
    calculate_all_metrics()