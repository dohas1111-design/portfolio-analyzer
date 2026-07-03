"""
Portfolio Analyzer
-------------------
Reads a list of stock holdings from a CSV file, fetches current prices,
and reports how the portfolio is doing.

FINANCE CONCEPTS USED HERE (explained once, used throughout):

- Shares:            how many units of a stock you own.
- Cost basis:        the price you paid per share when you bought it.
                      (Total cost = Shares * CostBasisPerShare)
- Market value:      what your shares are worth right now.
                      (Market value = Shares * CurrentPrice)
- Gain / Loss:       Market value - Total cost. Positive = profit (on paper),
                      negative = loss (on paper). It's "unrealized" until you
                      actually sell.
- Allocation:        what percentage of your total portfolio value sits in
                      each stock. Useful for spotting if you're overly
                      concentrated in one company.
"""

import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save charts to files instead of trying to pop up a window
import matplotlib.pyplot as plt

try:
    import yfinance as yf
except ImportError:
    print("Missing dependency. Run: pip install -r requirements.txt")
    sys.exit(1)


def load_holdings(csv_path: str) -> pd.DataFrame:
    """Read the holdings CSV into a table (DataFrame)."""
    df = pd.read_csv(csv_path)
    required_cols = {"Ticker", "Shares", "CostBasisPerShare"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required_cols}")
    return df


def fetch_current_prices(tickers: list[str]) -> dict[str, float]:
    """
    Get the latest price for each ticker from Yahoo Finance.
    Returns a dict like {"AAPL": 213.45, "MSFT": 441.20}
    """
    prices = {}
    for ticker in tickers:
        try:
            info = yf.Ticker(ticker).fast_info
            prices[ticker] = float(info["last_price"])
        except Exception as e:
            print(f"  Warning: couldn't fetch price for {ticker} ({e}). Skipping.")
            prices[ticker] = None
    return prices


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    """Add calculated columns: market value, cost, gain/loss, allocation %."""
    prices = fetch_current_prices(df["Ticker"].tolist())
    df["CurrentPrice"] = df["Ticker"].map(prices)

    # Drop any rows where we couldn't get a price, rather than crash
    df = df.dropna(subset=["CurrentPrice"]).copy()

    df["MarketValue"] = df["Shares"] * df["CurrentPrice"]
    df["TotalCost"] = df["Shares"] * df["CostBasisPerShare"]
    df["GainLoss"] = df["MarketValue"] - df["TotalCost"]
    df["GainLossPct"] = (df["GainLoss"] / df["TotalCost"]) * 100

    total_value = df["MarketValue"].sum()
    df["AllocationPct"] = (df["MarketValue"] / total_value) * 100

    return df.round(2)


def print_summary(df: pd.DataFrame) -> None:
    total_value = df["MarketValue"].sum()
    total_cost = df["TotalCost"].sum()
    total_gain = total_value - total_cost
    total_gain_pct = (total_gain / total_cost) * 100 if total_cost else 0

    print("\n=== Portfolio Summary ===")
    print(df[["Ticker", "Shares", "CurrentPrice", "MarketValue",
               "GainLoss", "GainLossPct", "AllocationPct"]].to_string(index=False))

    print("\n--- Totals ---")
    print(f"Total market value: ${total_value:,.2f}")
    print(f"Total cost basis:   ${total_cost:,.2f}")
    print(f"Total gain/loss:    ${total_gain:,.2f} ({total_gain_pct:+.2f}%)")


def save_outputs(df: pd.DataFrame, out_csv: str = "portfolio_report.csv",
                  out_chart: str = "allocation_chart.png") -> None:
    df.to_csv(out_csv, index=False)

    plt.figure(figsize=(6, 6))
    plt.pie(df["AllocationPct"], labels=df["Ticker"], autopct="%1.1f%%")
    plt.title("Portfolio Allocation")
    plt.savefig(out_chart, bbox_inches="tight")
    plt.close()

    print(f"\nSaved detailed report to: {out_csv}")
    print(f"Saved allocation chart to: {out_chart}")


if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "holdings.csv"
    holdings = load_holdings(csv_path)
    results = analyze(holdings)

    if results.empty:
        print("No valid prices were fetched. Check your ticker symbols or internet connection.")
        sys.exit(1)

    print_summary(results)
    save_outputs(results)