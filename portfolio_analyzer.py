"""
Portfolio Analyzer
-------------------
You tell it how much money you put into each stock (not how many shares).
It fetches a year of price history, figures out how many shares that money
would have bought, and tracks the value of your whole portfolio over time.

FINANCE CONCEPTS USED HERE:

- Amount invested:    the dollar amount you put into a stock. The script
                       works out (AmountInvested / price on day 1) = shares.
- Historical prices:  the price of a stock on every day over some past
                       period (here, 1 year) — lets us see a trend, not
                       just a single number.
- Daily return:       how much the portfolio's value changed from one day
                       to the next, as a percentage.
- Weight:             what fraction of your total current value sits in
                       each stock right now.
"""

import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import yfinance as yf
except ImportError:
    print("Missing dependency. Run: pip install -r requirements.txt")
    sys.exit(1)


def load_portfolio(csv_path: str) -> pd.DataFrame:
    """Read Ticker,AmountInvested pairs from the CSV."""
    df = pd.read_csv(csv_path)
    required = {"Ticker", "AmountInvested"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required}")
    return df


def fetch_year_of_history(tickers: list[str]) -> dict[str, pd.Series]:
    """
    Download 1 year of daily closing prices for each ticker.
    Returns {"AAPL": <Series of prices indexed by date>, ...}
    """
    histories = {}
    for ticker in tickers:
        try:
            data = yf.Ticker(ticker).history(period="1y")
            if data.empty:
                print(f"  Warning: no data returned for {ticker}. Skipping.")
                continue
            histories[ticker] = data["Close"]
        except Exception as e:
            print(f"  Warning: couldn't fetch history for {ticker} ({e}). Skipping.")
    return histories


def build_portfolio_value_series(portfolio: pd.DataFrame,
                                  histories: dict[str, pd.Series]) -> pd.DataFrame:
    """
    For each stock: shares bought = AmountInvested / price on the first
    available day. Then value on any later day = shares * price that day.
    Summing across stocks gives total portfolio value over time.
    """
    value_frames = []
    shares_per_ticker = {}

    for _, row in portfolio.iterrows():
        ticker = row["Ticker"]
        amount = row["AmountInvested"]
        if ticker not in histories:
            continue

        prices = histories[ticker]
        first_price = prices.iloc[0]
        shares = amount / first_price
        shares_per_ticker[ticker] = shares

        value_series = (prices * shares).rename(ticker)
        value_frames.append(value_series)

    if not value_frames:
        return pd.DataFrame(), {}

    combined = pd.concat(value_frames, axis=1).ffill().dropna()
    combined["TotalValue"] = combined.sum(axis=1)
    return combined, shares_per_ticker


def print_summary(portfolio: pd.DataFrame, combined: pd.DataFrame) -> None:
    total_invested = portfolio["AmountInvested"].sum()
    current_value = combined["TotalValue"].iloc[-1]
    profit = current_value - total_invested
    return_pct = (profit / total_invested) * 100

    print("\n=== Portfolio Summary ===")
    print(f"Total invested:  ${total_invested:,.2f}")
    print(f"Portfolio value: ${current_value:,.2f}")
    print(f"Profit/Loss:     ${profit:,.2f} ({return_pct:+.2f}%)")

    print("\n--- Current allocation ---")
    tickers = [c for c in combined.columns if c != "TotalValue"]
    for ticker in tickers:
        value = combined[ticker].iloc[-1]
        weight = (value / current_value) * 100
        print(f"{ticker}: ${value:,.2f}  ({weight:.1f}%)")


def save_charts(combined: pd.DataFrame,
                 line_chart_path: str = "portfolio_value_over_time.png",
                 pie_chart_path: str = "allocation_chart.png") -> None:
    tickers = [c for c in combined.columns if c != "TotalValue"]

    plt.figure(figsize=(9, 5))
    plt.plot(combined.index, combined["TotalValue"])
    plt.title("Portfolio Value Over Time (1 Year)")
    plt.xlabel("Date")
    plt.ylabel("Value ($)")
    plt.tight_layout()
    plt.savefig(line_chart_path)
    plt.close()

    latest = combined[tickers].iloc[-1]
    plt.figure(figsize=(6, 6))
    plt.pie(latest, labels=tickers, autopct="%1.1f%%")
    plt.title("Portfolio Allocation")
    plt.savefig(pie_chart_path, bbox_inches="tight")
    plt.close()

    print(f"\nSaved: {line_chart_path}")
    print(f"Saved: {pie_chart_path}")


def save_daily_returns(combined: pd.DataFrame,
                        out_path: str = "daily_returns.csv") -> None:
    """Day-over-day % change in total portfolio value."""
    returns = combined["TotalValue"].pct_change().dropna() * 100
    returns.to_frame(name="DailyReturnPct").to_csv(out_path)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "holdings.csv"
    portfolio = load_portfolio(csv_path)

    print("Fetching price history (this can take a few seconds)...")
    histories = fetch_year_of_history(portfolio["Ticker"].tolist())

    if not histories:
        print("No price data could be fetched. Check your tickers or internet connection.")
        sys.exit(1)

    combined, shares = build_portfolio_value_series(portfolio, histories)

    if combined.empty:
        print("Could not build a portfolio value series.")
        sys.exit(1)

    print_summary(portfolio, combined)
    save_charts(combined)
    save_daily_returns(combined)