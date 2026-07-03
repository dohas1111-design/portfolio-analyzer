"""
Portfolio Analyzer
-------------------
You tell it how much money you put into each stock. It fetches a year of
price history, tracks portfolio value over time, and now also calculates
standard risk metrics used in real finance/quant work.

FINANCE CONCEPTS IN THIS VERSION:

- Daily return:        r = (price_today - price_yesterday) / price_yesterday
                        How much value changed, as a fraction, from one day
                        to the next.

- Volatility:           How much returns bounce around their average — a
                        measure of risk. Bigger swings = higher volatility
                        = riskier. We annualize it (scale it to a "per year"
                        figure) by multiplying daily volatility by sqrt(252)
                        — 252 being roughly the number of trading days in a
                        year. This is the standard convention in finance.

- Maximum drawdown:     The worst peak-to-trough decline your portfolio
                        experienced. If your portfolio went from $10,000
                        down to $7,000 before recovering, that's a 30%
                        drawdown. It answers: "what's the worst it got?"
                        rather than just "how did it end up?"

- Sharpe ratio:         Return earned per unit of risk taken.
                        Sharpe = (annualized return - risk-free rate) / annualized volatility
                        The "risk-free rate" is what you'd earn doing
                        something safe instead (like a US Treasury bond) —
                        we default to 2%. Higher Sharpe = better return for
                        the risk you took on. Above 1 is generally considered
                        good, above 2 is very good.

- Correlation matrix:   Shows how closely two stocks move together, from
                        -1 (perfectly opposite) to +1 (move in lockstep).
                        Useful for diversification: if all your stocks are
                        highly correlated (close to +1), they'll likely all
                        drop together in a downturn — you're less protected
                        than you might think.
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import yfinance as yf
except ImportError:
    print("Missing dependency. Run: pip install -r requirements.txt")
    sys.exit(1)

TRADING_DAYS_PER_YEAR = 252
RISK_FREE_RATE = 0.02  # 2% annual, a simple stand-in for a safe return like a T-bill

# "Benchmarks" are indexes that represent "the market" as a whole, so you
# can answer: did I actually beat the market, or would I have done just as
# well (or better) putting my money in a simple index fund?
# ^GSPC = S&P 500 (500 large US companies). ^IXIC = NASDAQ Composite
# (heavier in tech). These are their ticker symbols on Yahoo Finance.
BENCHMARKS = {
    "S&P 500": "^GSPC",
    "NASDAQ": "^IXIC",
}


def load_portfolio(csv_path: str) -> pd.DataFrame:
    """Read Ticker,AmountInvested pairs from the CSV."""
    df = pd.read_csv(csv_path)
    required = {"Ticker", "AmountInvested"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required}")
    return df


def fetch_year_of_history(tickers: list[str]) -> dict[str, pd.Series]:
    """Download 1 year of daily closing prices for each ticker."""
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
                                  histories: dict[str, pd.Series]):
    """
    shares bought = AmountInvested / price on day 1.
    value on any later day = shares * price that day.
    Sums across stocks to get total portfolio value over time.
    """
    value_frames = []

    for _, row in portfolio.iterrows():
        ticker = row["Ticker"]
        amount = row["AmountInvested"]
        if ticker not in histories:
            continue

        prices = histories[ticker]
        shares = amount / prices.iloc[0]
        value_frames.append((prices * shares).rename(ticker))

    if not value_frames:
        return pd.DataFrame()

    combined = pd.concat(value_frames, axis=1).ffill().dropna()
    combined["TotalValue"] = combined.sum(axis=1)
    return combined


def compute_daily_returns(value_series: pd.Series) -> pd.Series:
    """r = (today - yesterday) / yesterday, as a decimal (0.01 = 1%)."""
    return value_series.pct_change().dropna()


def compute_annualized_volatility(daily_returns: pd.Series) -> float:
    """Standard deviation of daily returns, scaled to a yearly figure."""
    return daily_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)


def compute_max_drawdown(value_series: pd.Series) -> float:
    """
    Largest drop from a running peak. Returned as a negative percentage,
    e.g. -18.5 means the portfolio fell 18.5% from its highest point.
    """
    running_max = value_series.cummax()
    drawdown = (value_series - running_max) / running_max
    return drawdown.min() * 100


def compute_sharpe_ratio(daily_returns: pd.Series):
    """
    Annualized return vs annualized volatility, adjusted for the
    risk-free rate. Returns None if volatility is zero.
    """
    annualized_return = daily_returns.mean() * TRADING_DAYS_PER_YEAR
    annualized_vol = compute_annualized_volatility(daily_returns)
    if annualized_vol == 0:
        return None
    return (annualized_return - RISK_FREE_RATE) / annualized_vol


def compute_correlation_matrix(histories: dict[str, pd.Series]) -> pd.DataFrame:
    """
    Correlation between each pair of stocks' daily returns.
    +1 = always move together, 0 = unrelated, -1 = always move oppositely.
    """
    returns = {}
    for ticker, prices in histories.items():
        returns[ticker] = prices.pct_change().dropna()
    returns_df = pd.concat(returns, axis=1).dropna()
    return returns_df.corr()


def fetch_benchmark_history(period: str = "1y") -> dict[str, pd.Series]:
    """Download the same period of history for each benchmark index."""
    histories = {}
    for name, ticker in BENCHMARKS.items():
        try:
            data = yf.Ticker(ticker).history(period=period)
            if data.empty:
                print(f"  Warning: no data returned for {name} ({ticker}). Skipping.")
                continue
            histories[name] = data["Close"]
        except Exception as e:
            print(f"  Warning: couldn't fetch {name} ({e}). Skipping.")
    return histories


def compute_total_return_pct(value_series: pd.Series) -> float:
    """Percent change from the first value to the last value in a series."""
    start = value_series.iloc[0]
    end = value_series.iloc[-1]
    return (end - start) / start * 100


def print_benchmark_comparison(combined: pd.DataFrame,
                                benchmark_histories: dict[str, pd.Series]) -> dict:
    """
    Compares your portfolio's total return over the period to each
    benchmark's total return over that same period. This tells you whether
    your picks actually outperformed just buying "the market."
    """
    portfolio_return = compute_total_return_pct(combined["TotalValue"])

    print("\n=== Portfolio vs. Benchmarks ===")
    print(f"Your Portfolio: {portfolio_return:+.2f}%")

    results = {"Your Portfolio": portfolio_return}
    for name, prices in benchmark_histories.items():
        # Align to the same date range as your portfolio so it's a fair comparison
        aligned = prices.reindex(combined.index, method="ffill").dropna()
        if aligned.empty:
            continue
        bench_return = compute_total_return_pct(aligned)
        results[name] = bench_return
        beat_or_missed = "beat" if portfolio_return > bench_return else "underperformed"
        print(f"{name}: {bench_return:+.2f}%  (you {beat_or_missed} this benchmark)")

    return results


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


def print_risk_metrics(combined: pd.DataFrame) -> None:
    daily_returns = compute_daily_returns(combined["TotalValue"])
    volatility = compute_annualized_volatility(daily_returns)
    max_dd = compute_max_drawdown(combined["TotalValue"])
    sharpe = compute_sharpe_ratio(daily_returns)

    print("\n=== Risk Metrics ===")
    print(f"Annualized volatility: {volatility * 100:.2f}%")
    print(f"Maximum drawdown:      {max_dd:.2f}%")
    if sharpe is not None:
        print(f"Sharpe ratio:           {sharpe:.2f}")
    else:
        print("Sharpe ratio:           N/A (zero volatility)")


def print_correlation_matrix(histories: dict[str, pd.Series]) -> pd.DataFrame:
    corr = compute_correlation_matrix(histories)
    print("\n=== Correlation Matrix (daily returns) ===")
    print(corr.round(2).to_string())
    return corr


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


def save_correlation_heatmap(corr: pd.DataFrame, out_path: str = "correlation_heatmap.png") -> None:
    plt.figure(figsize=(6, 5))
    im = plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(im, label="Correlation")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45)
    plt.yticks(range(len(corr.index)), corr.index)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
    plt.title("Correlation Matrix")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")


def save_benchmark_chart(combined: pd.DataFrame,
                          benchmark_histories: dict[str, pd.Series],
                          out_path: str = "benchmark_comparison.png") -> None:
    """
    Line chart comparing your portfolio's growth to each benchmark's growth,
    all "indexed" to start at 100 — this makes it easy to compare % growth
    even though the raw index/portfolio values are totally different scales
    (e.g. S&P 500 sits around 5000+, your portfolio might be a few thousand
    dollars).
    """
    plt.figure(figsize=(9, 5))

    portfolio_indexed = combined["TotalValue"] / combined["TotalValue"].iloc[0] * 100
    plt.plot(portfolio_indexed.index, portfolio_indexed, label="Your Portfolio", linewidth=2)

    for name, prices in benchmark_histories.items():
        aligned = prices.reindex(combined.index, method="ffill").dropna()
        if aligned.empty:
            continue
        indexed = aligned / aligned.iloc[0] * 100
        plt.plot(indexed.index, indexed, label=name, linestyle="--")

    plt.title("Portfolio vs. Benchmarks (Indexed to 100)")
    plt.xlabel("Date")
    plt.ylabel("Growth (start = 100)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")


def save_outputs(combined: pd.DataFrame, corr: pd.DataFrame) -> None:
    combined.to_csv("portfolio_value_history.csv")
    daily_returns = compute_daily_returns(combined["TotalValue"]) * 100
    daily_returns.to_frame(name="DailyReturnPct").to_csv("daily_returns.csv")
    corr.to_csv("correlation_matrix.csv")
    print("Saved: portfolio_value_history.csv")
    print("Saved: daily_returns.csv")
    print("Saved: correlation_matrix.csv")


if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "holdings.csv"
    portfolio = load_portfolio(csv_path)

    print("Fetching price history (this can take a few seconds)...")
    histories = fetch_year_of_history(portfolio["Ticker"].tolist())

    if not histories:
        print("No price data could be fetched. Check your tickers or internet connection.")
        sys.exit(1)

    combined = build_portfolio_value_series(portfolio, histories)

    if combined.empty:
        print("Could not build a portfolio value series.")
        sys.exit(1)

    print_summary(portfolio, combined)
    print_risk_metrics(combined)

    corr = None
    if len(histories) > 1:
        corr = print_correlation_matrix(histories)
    else:
        print("\n(Correlation matrix needs at least 2 stocks — skipped.)")

    print("\nFetching benchmark data (S&P 500, NASDAQ)...")
    benchmark_histories = fetch_benchmark_history()
    if benchmark_histories:
        print_benchmark_comparison(combined, benchmark_histories)
    else:
        print("Could not fetch benchmark data — skipping comparison.")

    save_charts(combined)
    if benchmark_histories:
        save_benchmark_chart(combined, benchmark_histories)

    if corr is not None:
        save_correlation_heatmap(corr)
        save_outputs(combined, corr)
    else:
        combined.to_csv("portfolio_value_history.csv")
        (compute_daily_returns(combined["TotalValue"]) * 100).to_frame(
            name="DailyReturnPct").to_csv("daily_returns.csv")