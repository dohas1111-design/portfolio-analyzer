# QuantView — Portfolio Analytics Dashboard

A professional FinTech dashboard for quantitative portfolio analysis. Built with Python, it combines live market data, risk analytics, and portfolio optimization into a modern interactive web interface.

---

## Features

### Portfolio Tracking
- Live prices fetched from Yahoo Finance
- 1-year historical price history
- Current market value, profit/loss, and percentage return
- Per-stock allocation and weight

### Risk Analytics
- Annualized volatility
- Maximum drawdown
- Sharpe ratio
- Historical and Parametric Value at Risk (VaR) at 95% confidence
- Worst historical day
- Correlation matrix across holdings

### Benchmark Comparison
- Portfolio return vs. S&P 500 and NASDAQ
- Indexed growth chart for fair visual comparison

### Monte Carlo Simulation
- 2,000 simulated 1-year portfolio paths
- 5th / 50th / 95th percentile outcomes

### Portfolio Optimization (Modern Portfolio Theory)
- Maximum Sharpe Ratio portfolio
- Minimum Variance portfolio
- Efficient Frontier (5,000 random portfolios)

### Dashboard
- Dark-mode FinTech UI built with Streamlit and Plotly
- Sidebar navigation (Dashboard, Portfolio, Analytics, Optimization, Risk)
- KPI cards, interactive charts, and a holdings table

---

## Setup

**1. Clone the repository**
```
git clone https://github.com/dohas1111-design/portfolio-analyzer.git
cd portfolio-analyzer
```

**2. Create and activate a virtual environment**
```
python -m venv venv
```
- Windows: `venv\Scripts\activate`
- Mac/Linux: `source venv/bin/activate`

**3. Install dependencies**
```
pip install -r requirements.txt
```

---

## Usage

### Edit your holdings

Open `holdings.csv` and enter the stocks you want to track and the dollar amount you invested in each:

```
Ticker,AmountInvested
AAPL,2000
MSFT,1500
NVDA,1000
```

### Run the dashboard

```
streamlit run dashboard.py
```

This opens the interactive dashboard in your browser at `http://localhost:8501`.

### Run the CLI version (optional)

If you prefer terminal output only:

```
python portfolio_analyzer.py
```

This prints the full analysis and saves charts and CSV files locally.

---

## Project Structure

```
portfolio-analyzer/
├── dashboard.py           # Streamlit dashboard (UI layer)
├── portfolio_analyzer.py  # All financial calculations (backend)
├── holdings.csv           # Your stock holdings (edit this)
├── requirements.txt       # Python dependencies
└── README.md
```

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| yfinance | Live and historical market data |
| pandas / numpy | Data processing and math |
| scipy | Portfolio optimization (SLSQP solver) |
| Streamlit | Web dashboard framework |
| Plotly | Interactive charts |
| matplotlib | CLI chart generation |

---

## Dependencies

```
pandas
yfinance
matplotlib
numpy
scipy
streamlit
plotly
```

Install all with:
```
pip install -r requirements.txt
```

---

## Notes

- Prices are fetched live from Yahoo Finance — an internet connection is required.
- The "amount invested" in `holdings.csv` is treated as the dollar amount you put in on the first available trading day of the past year, used to calculate how many shares that would have bought.
- This project is for educational and portfolio-tracking purposes only — not financial advice.

---

## License

MIT