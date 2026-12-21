"""Data layer: where daily prices come from.

Everything else in the tool works on one plain table of daily prices and never
knows its source:

- rows: one per trading day, dates as the index (a pandas DatetimeIndex), oldest first
- columns: one per asset, named by its Bloomberg ticker, e.g. "BMO CN Equity"
- values: prices as floats, all positive, adjusted for dividends and splits
- missing prices: left as NaN, not filled in (daily_returns in M2 drops those dates)

Two sources produce that table:
- synthetic_prices: made-up prices with a covariance we choose, so tests know the
  right answer in advance. Tests use this; they never need a Terminal or the internet.
- load_csv_prices / get_daily_prices: prices exported from a Bloomberg Terminal to CSV
  (for example with Excel's BDH function).

Bloomberg data is licensed, so real exports live in data/, which git ignores.
Nothing outside this file reads price files.
"""

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252

# BDH settings for the price export: every weekday so all columns line up, holidays
# left blank, prices adjusted for dividends and splits
BDH_OPTIONS = ('"Days=W"', '"Fill=B"', '"CshAdjNormal=Y"', '"CshAdjAbnormal=Y"', '"CapChg=Y"')

TEMPLATE_STEPS = [
    "How to turn this into the price CSV (on a computer with the Bloomberg Terminal and Excel add-in)",
    "",
    "1. Open this file with the Bloomberg add-in loaded. If the cells show #NAME?, use the",
    "   Bloomberg tab and choose Refresh Workbook (or Refresh Entire Workbook).",
    "2. Wait until every column on the Prices sheet has filled in down to recent dates.",
    "3. Check a few tickers at the bottom: each should have a recent price.",
    "   '#N/A Invalid Security' means that ticker needs correcting in row 1.",
    "4. Select the whole Prices sheet, Copy, then Paste Special > Values.",
    "5. File > Save As > CSV (Comma delimited), saving only the Prices sheet,",
    "   in the project's data/ folder, under any name (e.g. exampleprices.csv).",
    "",
    "Bloomberg data is licensed: keep it in data/, never commit or upload it.",
]


def price_template(tickers, path, start, end, currency="CAD"):
    """Write an Excel sheet that pulls daily prices for `tickers` from Bloomberg.

    Opened on a Bloomberg Terminal, its BDH formulas fill in the prices; saved as CSV,
    it's the price export load_csv_prices reads. Layout: "Dates" in A1 and the tickers
    across row 1; in row 2, a BDH formula in A2 that fills the dates and the first
    ticker's prices, and in C2 onwards formulas that fill prices only ("Dates=H").

    tickers: full Bloomberg tickers, e.g. "BMO CN Equity".
    start, end: dates as "YYYYMMDD" or anything pandas reads as a date.
    currency: every price is converted to this currency, so the portfolio adds up in
        one currency. None leaves each price in its own currency.
    A second sheet, "How to", lists the steps on the Terminal.
    """
    import openpyxl
    from openpyxl.styles import Font

    tickers = list(dict.fromkeys(tickers))
    if not tickers:
        raise ValueError("no tickers to put in the template")
    start, end = (pd.Timestamp(d).strftime("%Y%m%d") for d in (start, end))
    options = list(BDH_OPTIONS) + ([f'"Currency={currency}"'] if currency else [])

    wb = openpyxl.Workbook()
    sheet = wb.active
    sheet.title = "Prices"
    sheet["A1"] = "Dates"
    for j, ticker in enumerate(tickers, start=2):
        column = openpyxl.utils.get_column_letter(j)
        sheet[f"{column}1"] = ticker
        hide_dates = [] if j == 2 else ['"Dates=H"']
        formula_cell = "A2" if j == 2 else f"{column}2"
        sheet[formula_cell] = (f'=BDH({column}$1,"PX_LAST","{start}","{end}",'
                               + ",".join(options + hide_dates) + ")")
        sheet.column_dimensions[column].width = max(14, len(ticker) + 2)
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    sheet.column_dimensions["A"].width = 12
    # ISO dates, so the CSV can't be misread as day/month or month/day. Formatting the
    # whole column (not a block of cells) keeps Excel from writing empty rows to the CSV.
    sheet.column_dimensions["A"].number_format = "yyyy-mm-dd"

    how_to = wb.create_sheet("How to")
    for i, line in enumerate(TEMPLATE_STEPS, start=1):
        how_to[f"A{i}"] = line
    how_to["A1"].font = Font(bold=True)
    how_to.column_dimensions["A"].width = 95

    wb.save(path)
    return path


def synthetic_prices(cov, days, seed=0, start="2020-01-01", start_price=100.0):
    """Made-up daily prices whose returns have a chosen covariance.

    cov: annualized covariance matrix. A pandas DataFrame names the columns by its
        tickers; a plain array gives columns A0, A1, ...
    days: number of daily returns. The table has days + 1 rows: the starting prices,
        then one row per day.
    seed: the same seed always gives exactly the same prices.

    Daily returns are drawn from a normal distribution with mean 0 and covariance
    cov / 252. Each price grows by its daily return: start_price * (1 + returns).cumprod().
    Dates are business days from start.
    """
    tickers = list(cov.columns) if isinstance(cov, pd.DataFrame) else [f"A{i}" for i in range(len(cov))]
    cov = np.asarray(cov, dtype=float)
    if days < 1:
        raise ValueError(f"days must be at least 1, got {days}")

    rng = np.random.default_rng(seed)
    returns = rng.multivariate_normal(np.zeros(len(cov)), cov / TRADING_DAYS_PER_YEAR, size=days)
    growth = np.vstack([np.ones(len(cov)), np.cumprod(1 + returns, axis=0)])
    dates = pd.bdate_range(start, periods=days + 1)
    return pd.DataFrame(start_price * growth, index=dates, columns=tickers)


def load_csv_prices(path):
    """Prices from a CSV exported from a Bloomberg Terminal.

    Expected layout (to be confirmed against a real export): a header row of tickers,
    then one row per date, with the dates in the first column.

    Bloomberg's error cells, anything starting with "#N/A" (e.g. "#N/A N/A",
    "#N/A Field Not Applicable"), become NaN. Any other text in a price cell raises a
    ValueError naming the column, rather than being silently dropped.
    Returns the price table, sorted oldest first.
    """
    raw = pd.read_csv(path, index_col=0, dtype=str, keep_default_na=False)
    # Rows with no date (e.g. empty lines Excel adds at the end) carry no prices: skip them
    raw = raw.loc[raw.index.str.strip() != ""]
    raw.index = pd.to_datetime(raw.index)
    raw.index.name = "date"

    prices = {}
    for ticker, column in raw.items():
        text = column.str.strip()
        # Bloomberg's "no value" markers and empty cells both mean a missing price
        text = text.mask(text.str.startswith("#N/A") | (text == ""))
        try:
            prices[ticker] = pd.to_numeric(text)
        except ValueError as err:
            raise ValueError(f"column {ticker!r} has a value that isn't a price: {err}") from None

    return pd.DataFrame(prices, index=raw.index).astype(float).sort_index()


def get_daily_prices(tickers, start, end, path):
    """Daily prices for the listed tickers from start to end (inclusive), from the CSV at path.

    This is what the rest of the tool calls. Raises a ValueError naming any ticker
    that isn't in the file.
    """
    prices = load_csv_prices(path)
    missing = [t for t in tickers if t not in prices.columns]
    if missing:
        raise ValueError(f"not in {path}: {', '.join(missing)}")
    return prices.loc[pd.Timestamp(start):pd.Timestamp(end), list(tickers)]
