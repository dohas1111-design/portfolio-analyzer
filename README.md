# Portfolio Analyzer

A simple command-line tool that reads your stock holdings from a CSV file,
fetches current prices, and reports your portfolio's value, gains/losses,
and allocation — plus a pie chart.

## Setup

1. Create a virtual environment (keeps this project's packages separate from
   the rest of your system):
   python -m venv venv
2. Activate it:
   - Windows: venv\Scripts\activate
   - Mac/Linux: source venv/bin/activate
3. Install dependencies:
   pip install -r requirements.txt

## Usage

1. Edit holdings.csv with your own stocks.
2. Run: python portfolio_analyzer.py
3. Check the terminal output, plus the generated portfolio_report.csv
   and allocation_chart.png.

## Notes

- Prices are fetched live from Yahoo Finance via the yfinance package,
  so you need an internet connection.
- This is for learning/tracking purposes only — not financial advice.