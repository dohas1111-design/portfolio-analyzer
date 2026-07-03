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

VAR_CONFIDENCE = 0.95      # "95% VaR" is the standard default used in finance
MC_SIMULATIONS = 2000      # how many random future paths to simulate
MC_DAYS = 252              # simulate 1 year ahead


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


def compute_historical_var(daily_returns: pd.Series, confidence: float = VAR_CONFIDENCE) -> float:
    """
    Historical Value at Risk (VaR): "On the worst 5% of days (at 95%
    confidence), how much did the portfolio lose, based on what actually
    happened historically?"

    Method: look at the actual distribution of past daily returns and find
    the cutoff below which only (1 - confidence) of days fell. E.g. at 95%
    confidence, we find the 5th percentile daily return — 95% of days were
    better than this, 5% were worse.

    Returned as a negative percentage (e.g. -3.2 means a 3.2% one-day loss).
    """
    percentile = (1 - confidence) * 100
    return np.percentile(daily_returns, percentile) * 100


def compute_parametric_var(daily_returns: pd.Series, confidence: float = VAR_CONFIDENCE) -> float:
    """
    Parametric (variance-covariance) VaR: same question as historical VaR,
    but instead of using the actual observed returns, it assumes returns
    follow a normal distribution (a bell curve) defined by the historical
    mean and standard deviation. Quicker to compute, and standard in
    industry, but less accurate if real returns have "fat tails" (more
    extreme days than a bell curve predicts — common in real markets).
    """
    from scipy.stats import norm
    z_score = norm.ppf(1 - confidence)  # e.g. -1.645 for 95% confidence
    mean = daily_returns.mean()
    std = daily_returns.std()
    return (mean + z_score * std) * 100


def compute_worst_day(daily_returns: pd.Series) -> tuple:
    """The single worst day in the historical data: (date, % return)."""
    worst_date = daily_returns.idxmin()
    worst_return = daily_returns.loc[worst_date] * 100
    return worst_date, worst_return


def compute_expected_annual_return(daily_returns: pd.Series) -> float:
    """Average daily return scaled up to a 'per year' figure."""
    return daily_returns.mean() * TRADING_DAYS_PER_YEAR * 100


def run_monte_carlo_simulation(current_value: float, daily_returns: pd.Series,
                                days: int = MC_DAYS, simulations: int = MC_SIMULATIONS) -> np.ndarray:
    """
    Monte Carlo simulation: since we can't know the future, we simulate
    thousands of *possible* futures instead. Each simulated day, the
    portfolio's value moves by a randomly drawn daily return — drawn from
    a normal distribution shaped like your portfolio's own historical mean
    and volatility. Doing this thousands of times gives a spread of
    plausible outcomes a year from now, rather than a single guess.

    Returns an array of shape (simulations, days) — every simulated path,
    day by day.
    """
    mean = daily_returns.mean()
    std = daily_returns.std()

    # Random daily returns for every simulation and every day at once
    random_daily_returns = np.random.normal(mean, std, size=(simulations, days))

    # Turn each day's % return into a running (compounding) value path
    growth_factors = 1 + random_daily_returns
    cumulative_growth = np.cumprod(growth_factors, axis=1)
    value_paths = current_value * cumulative_growth
    return value_paths


def print_risk_analysis(combined: pd.DataFrame) -> np.ndarray:
    daily_returns = compute_daily_returns(combined["TotalValue"])
    current_value = combined["TotalValue"].iloc[-1]

    hist_var = compute_historical_var(daily_returns)
    param_var = compute_parametric_var(daily_returns)
    worst_date, worst_return = compute_worst_day(daily_returns)
    expected_return = compute_expected_annual_return(daily_returns)

    print("\n=== Risk Analysis ===")
    print(f"Historical VaR (95%):  {hist_var:.2f}%  "
          f"(≈ ${abs(hist_var) / 100 * current_value:,.2f} potential one-day loss)")
    print(f"Parametric VaR (95%):  {param_var:.2f}%  "
          f"(≈ ${abs(param_var) / 100 * current_value:,.2f} potential one-day loss)")
    print(f"Worst historical day:  {worst_return:.2f}% on {worst_date.date()}")
    print(f"Expected yearly return: {expected_return:+.2f}% (based on this year's average)")

    print("\nRunning Monte Carlo simulation (2,000 possible 1-year futures)...")
    paths = run_monte_carlo_simulation(current_value, daily_returns)
    ending_values = paths[:, -1]

    p5, p50, p95 = np.percentile(ending_values, [5, 50, 95])
    print(f"  5th percentile (pessimistic): ${p5:,.2f}")
    print(f"  50th percentile (median):     ${p50:,.2f}")
    print(f"  95th percentile (optimistic): ${p95:,.2f}")

    return paths


def save_monte_carlo_chart(paths: np.ndarray, current_value: float,
                            out_path: str = "monte_carlo_simulation.png") -> None:
    plt.figure(figsize=(9, 5))
    # Plot a sample of paths (plotting all 2000 would be unreadable/slow)
    sample_size = min(200, paths.shape[0])
    for i in range(sample_size):
        plt.plot(paths[i], color="steelblue", alpha=0.05)

    median_path = np.median(paths, axis=0)
    plt.plot(median_path, color="black", linewidth=2, label="Median simulated path")
    plt.axhline(current_value, color="red", linestyle="--", label="Starting value")

    plt.title("Monte Carlo Simulation: Possible 1-Year Futures")
    plt.xlabel("Trading Days Ahead")
    plt.ylabel("Portfolio Value ($)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")


def compute_returns_matrix(histories: dict[str, pd.Series]) -> pd.DataFrame:
    """Daily returns for every ticker, aligned by date, as one table."""
    returns = {ticker: prices.pct_change().dropna() for ticker, prices in histories.items()}
    return pd.concat(returns, axis=1).dropna()


def portfolio_performance(weights: np.ndarray, mean_returns: pd.Series,
                           cov_matrix: pd.DataFrame) -> tuple:
    """
    Given a set of weights (what fraction of the portfolio is in each
    stock), return the portfolio's annualized (expected return, volatility).

    Expected return = weighted average of each stock's expected return.
    Volatility uses the covariance matrix — this is what captures
    diversification: two volatile stocks that move *opposite* each other
    can combine into a less volatile portfolio than either alone.
    """
    port_return = np.dot(weights, mean_returns) * TRADING_DAYS_PER_YEAR
    port_variance = np.dot(weights.T, np.dot(cov_matrix * TRADING_DAYS_PER_YEAR, weights))
    port_vol = np.sqrt(port_variance)
    return port_return, port_vol


def optimize_max_sharpe(mean_returns: pd.Series, cov_matrix: pd.DataFrame) -> np.ndarray:
    """
    Finds the mix of stocks (weights) that maximizes the Sharpe ratio —
    the best return per unit of risk. This is the portfolio a rational
    investor who only cares about risk-adjusted return would pick.

    We use scipy's optimizer, which is built for exactly this kind of
    problem: search for the best inputs (weights) to minimize/maximize
    some formula, subject to constraints (weights must sum to 100%, and
    here we don't allow negative weights — no short-selling).
    """
    from scipy.optimize import minimize

    num_assets = len(mean_returns)

    def negative_sharpe(weights):
        port_return, port_vol = portfolio_performance(weights, mean_returns, cov_matrix)
        return -(port_return - RISK_FREE_RATE) / port_vol  # negative because we minimize

    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)  # weights sum to 1
    bounds = tuple((0, 1) for _ in range(num_assets))                # no short-selling
    initial_guess = num_assets * [1.0 / num_assets]                  # start equally weighted

    result = minimize(negative_sharpe, initial_guess, method="SLSQP",
                       bounds=bounds, constraints=constraints)
    return result.x


def optimize_min_variance(mean_returns: pd.Series, cov_matrix: pd.DataFrame) -> np.ndarray:
    """
    Finds the mix of stocks with the lowest possible volatility, regardless
    of return. This is the most defensive portfolio achievable from this
    set of stocks.
    """
    from scipy.optimize import minimize

    num_assets = len(mean_returns)

    def portfolio_vol(weights):
        return portfolio_performance(weights, mean_returns, cov_matrix)[1]

    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)
    bounds = tuple((0, 1) for _ in range(num_assets))
    initial_guess = num_assets * [1.0 / num_assets]

    result = minimize(portfolio_vol, initial_guess, method="SLSQP",
                       bounds=bounds, constraints=constraints)
    return result.x


def generate_random_portfolios(mean_returns: pd.Series, cov_matrix: pd.DataFrame,
                                n: int = 5000) -> pd.DataFrame:
    """
    Generates n random portfolios (random weight combinations) and records
    each one's (return, volatility, Sharpe ratio). Plotting all of them
    traces out the shape of the 'efficient frontier' — the boundary of
    the best possible risk/return combinations available from this set
    of stocks.
    """
    num_assets = len(mean_returns)
    results = []

    for _ in range(n):
        weights = np.random.random(num_assets)
        weights /= np.sum(weights)  # normalize so they sum to 1
        port_return, port_vol = portfolio_performance(weights, mean_returns, cov_matrix)
        sharpe = (port_return - RISK_FREE_RATE) / port_vol
        results.append({"Return": port_return, "Volatility": port_vol, "Sharpe": sharpe})

    return pd.DataFrame(results)


def print_optimization_results(tickers: list[str], mean_returns: pd.Series,
                                cov_matrix: pd.DataFrame) -> dict:
    max_sharpe_weights = optimize_max_sharpe(mean_returns, cov_matrix)
    min_var_weights = optimize_min_variance(mean_returns, cov_matrix)

    max_sharpe_return, max_sharpe_vol = portfolio_performance(max_sharpe_weights, mean_returns, cov_matrix)
    min_var_return, min_var_vol = portfolio_performance(min_var_weights, mean_returns, cov_matrix)

    print("\n=== Portfolio Optimization ===")
    print("\n--- Maximum Sharpe Ratio Portfolio ---")
    print(f"Expected annual return: {max_sharpe_return * 100:+.2f}%")
    print(f"Annual volatility:      {max_sharpe_vol * 100:.2f}%")
    print(f"Sharpe ratio:            {(max_sharpe_return - RISK_FREE_RATE) / max_sharpe_vol:.2f}")
    print("Suggested weights:")
    for ticker, weight in zip(tickers, max_sharpe_weights):
        print(f"  {ticker}: {weight * 100:.1f}%")

    print("\n--- Minimum Variance Portfolio ---")
    print(f"Expected annual return: {min_var_return * 100:+.2f}%")
    print(f"Annual volatility:      {min_var_vol * 100:.2f}%")
    print("Suggested weights:")
    for ticker, weight in zip(tickers, min_var_weights):
        print(f"  {ticker}: {weight * 100:.1f}%")

    return {
        "max_sharpe": {"weights": max_sharpe_weights, "return": max_sharpe_return, "vol": max_sharpe_vol},
        "min_var": {"weights": min_var_weights, "return": min_var_return, "vol": min_var_vol},
    }


def save_efficient_frontier_chart(random_portfolios: pd.DataFrame, optimization_results: dict,
                                   out_path: str = "efficient_frontier.png") -> None:
    plt.figure(figsize=(9, 6))
    scatter = plt.scatter(random_portfolios["Volatility"], random_portfolios["Return"],
                           c=random_portfolios["Sharpe"], cmap="viridis", alpha=0.4, s=8)
    plt.colorbar(scatter, label="Sharpe Ratio")

    max_sharpe = optimization_results["max_sharpe"]
    min_var = optimization_results["min_var"]

    plt.scatter(max_sharpe["vol"], max_sharpe["return"], color="red", marker="*",
                s=400, edgecolors="black", label="Max Sharpe Portfolio")
    plt.scatter(min_var["vol"], min_var["return"], color="blue", marker="*",
                s=400, edgecolors="black", label="Min Variance Portfolio")

    plt.title("Efficient Frontier")
    plt.xlabel("Annual Volatility (Risk)")
    plt.ylabel("Annual Expected Return")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")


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

    mc_paths = print_risk_analysis(combined)

    optimization_results = None
    random_portfolios = None
    if len(histories) > 1:
        returns_matrix = compute_returns_matrix(histories)
        mean_returns = returns_matrix.mean()
        cov_matrix = returns_matrix.cov()
        tickers = list(histories.keys())

        optimization_results = print_optimization_results(tickers, mean_returns, cov_matrix)
        print("\nGenerating efficient frontier (5,000 random portfolios)...")
        random_portfolios = generate_random_portfolios(mean_returns, cov_matrix)
    else:
        print("\n(Portfolio optimization needs at least 2 stocks — skipped.)")

    save_charts(combined)
    if benchmark_histories:
        save_benchmark_chart(combined, benchmark_histories)

    save_monte_carlo_chart(mc_paths, combined["TotalValue"].iloc[-1])

    if random_portfolios is not None:
        save_efficient_frontier_chart(random_portfolios, optimization_results)

    if corr is not None:
        save_correlation_heatmap(corr)
        save_outputs(combined, corr)
    else:
        combined.to_csv("portfolio_value_history.csv")
        (compute_daily_returns(combined["TotalValue"]) * 100).to_frame(
            name="DailyReturnPct").to_csv("daily_returns.csv")