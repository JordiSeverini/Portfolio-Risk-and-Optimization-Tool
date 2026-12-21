# Using the portfolio optimizer

The full guide, including the Bloomberg exports. For a run on made-up data, use `python scripts/demo.py`.

A tool for funds to check how risky and how diversified a portfolio really is, before a trade and periodically.

It builds a **minimum-variance portfolio** from the covariance of the assets only (no forecasts of returns), with three limits the fund sets: a **position limit**, an **exposure cap** and a **diversification floor**. Diversification is measured as the **effective number of independent bets**, so two assets that move together count as less than two bets.

A fund gives it two Bloomberg exports (its holdings from PORT, and daily prices) and gets back a one-page report:

- **Current** holdings: volatility, number of bets, share of risk in the largest market-wide move
- **Proposed** holdings after a trade (optional): the same measures, and what changed
- **Optimized** portfolio for the same assets, scaled to the fund's volatility target, in dollars
- **Backtest** (optional): how the approach would have done over past months, against two benchmark portfolios and, optionally, market indices such as the S&P 500

## Quick start

```bash
# 1. Build the Bloomberg price template from the fund's PORT export
python scripts/make_price_template.py --holdings data/example.xlsx

# 2. On a Bloomberg Terminal: open data/price_template.xlsx, let it fill in,
#    paste as values and save it as data/exampleprices.csv

# 3. Run the holdings check
python scripts/check_holdings.py --prices data/exampleprices.csv --holdings data/example.xlsx \
    --target 0.05 --min-bets 4 --max-position 0.3 --max-gross 1.5
```

`example.xlsx` and `exampleprices.csv` stand for your own PORT export and price CSV: use their file names, whatever they are. Add `--proposed data/after_trade.xlsx` to test a trade, and `--backtest` to add the backtest.

Long commands in this README are split over lines with `\`, which works on macOS and Linux. In Windows PowerShell, put the whole command on one line, or end each line with a backtick (`` ` ``) instead.

## Install

Needs Python 3.11 or later. From the project folder:

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell
# source .venv/bin/activate         # macOS / Linux
pip install -e .[dev]
```

Check it works:

```bash
pytest
```

Every test runs on made-up data, so no Bloomberg Terminal or internet connection is needed. Re-run `pip install -e .[dev]` whenever `pyproject.toml` changes.

## Getting the data from Bloomberg

Both files go in the `data/` folder. **Bloomberg data is licensed: keep it in `data/`, which git ignores, and never commit it or upload it anywhere.** The tool only reads files, so it runs on any computer that has them; only the export steps need a Terminal.

### 1. Holdings: export from PORT

On the Terminal, `PORT <GO>`, choose the fund's portfolio, show securities by **ticker** and the portfolio in **CAD**, then **Export data in Excel format**. Save the file as it comes (`.xlsx`) in `data/`, for example `data/example.xlsx`. No tidying is needed. The tool:

- skips PORT's information block, its two header rows, the Total row and the sector rows, and keeps only the securities
- weights each position by **market value divided by the fund's total**, taking the fund's capital from the **Total** row, so cash is counted correctly
- treats currency lines (e.g. `CAD`) as cash
- **sets options aside** (e.g. `XYZ 12 C30`): their value doesn't move in a straight line with a price, so they're left out of the risk measures and listed separately in the report
- adds Bloomberg's `Equity` key to short tickers (`BMO CN` becomes `BMO CN Equity`) so they match the prices

A plain CSV also works: either market values (pass `--capital`) or weights as decimals of capital:

```
Ticker,Weight
BMO CN Equity,0.25
TD CN Equity,0.20
```

### 2. Prices: build the template, fill it in on the Terminal

```bash
python scripts/make_price_template.py --holdings data/example.xlsx
```

This writes `data/price_template.xlsx`: every stock in the holdings across row 1, with Bloomberg BDH formulas that pull daily prices adjusted for dividends and splits, converted to CAD, with holidays left blank. A "How to" sheet inside lists the Terminal steps.

| Option | What it does |
|---|---|
| `--holdings` | The holdings export the tickers come from |
| `--add "ABX CN"` | Adds a ticker you're thinking of buying (repeat for more) |
| `--proposed` | Adds every ticker in a proposed-trade file |
| `--start`, `--end` | Date range, YYYYMMDD (default 1 January 2021 to today) |
| `--currency` | Currency for every price (default CAD; `none` leaves them as they are) |
| `--out` | Where to write the template (default `data/price_template.xlsx`) |

On the Terminal: open the template, **Bloomberg tab → Refresh Workbook** if needed, wait for every column to fill, **Paste Special → Values**, then **Save As → CSV** as `data/exampleprices.csv`. The result looks like:

```
Dates,BMO CN Equity,TD CN Equity,MSFT US Equity
2021-01-04,100.00,50.00,200.00
2021-01-05,100.60,50.30,199.80
2021-01-06,101.10,,201.20
```

- Blank cells are days a market was closed; the tool drops any date where one of the holdings has no price, so every asset is compared on the same days.
- Empty rows at the end of the CSV are skipped.
- Extra tickers are fine; only the ones in the holdings are used. If a holding has no prices, the tool stops and names it.
- At least two years of history are needed; four to five years if you want the backtest.

### 3. A proposed trade (optional)

Copy the holdings file, edit it to show the portfolio after the trade (change market values, add a row for a new stock, delete a row you would sell entirely), and pass it with `--proposed`. Include any new stock in the price template with `--add` or `--proposed`.

## Running the check

```bash
python scripts/check_holdings.py --prices data/exampleprices.csv --holdings data/example.xlsx \
    --proposed data/after_trade.xlsx --target 0.05 \
    --min-bets 4 --max-position 0.3 --max-gross 1.5 --backtest
```

| Option | Meaning |
|---|---|
| `--prices` | The price CSV |
| `--holdings` | The current holdings (PORT export, or a ticker/weight or market value CSV) |
| `--proposed` | Optional: the holdings after a proposed trade |
| `--capital` | The fund's capital in dollars, cash included. Taken from a PORT export's Total row if left out |
| `--target` | Volatility target for the whole portfolio, cash included, e.g. `0.05` for 5% a year |
| `--min-bets` | Diversification floor: at least this many independent bets |
| `--max-position` | Position limit: no single weight in the optimized mix above this, long or short, e.g. `0.3` |
| `--max-gross` | Exposure cap: longs plus shorts at most this multiple of the mix. `1` means no shorting |
| `--window` | Days of returns used to estimate the covariance (default 504, about two years) |
| `--bets-measure` | `torsion` (default) or `pca`, see below |
| `--backtest` | Also run the monthly backtest (takes from seconds to about a minute) |
| `--risk-free` | Yearly risk-free rate for the backtest's Sharpe ratio (default 0) |
| `--exclude "NEWCO US"` | Leaves a stock out of the backtest only, e.g. one with a short or patchy price history (repeat for more). The holdings check still includes it |
| `--benchmark "SPY US"` | Adds a market index to the backtest for comparison (repeat for more). It must be in the price file: build the template with `--add "SPY US"` |

The report is printed and saved next to the holdings file as `<holdings name>_report.txt`, with the weights table as `<holdings name>_weights.csv`. Its `… change $` columns are the dollar trades to move from the current holdings to the proposed or optimized portfolio.

### Reading the report

- **Volatility:** how much the whole portfolio is expected to swing in a year, cash included.
- **Bets:** the effective number of independent bets. Higher means the risk is spread over more separate sources.
- **Largest move:** the share of risk coming from the single biggest market-wide move, the pattern most of the stocks move together in. A high number means most of the portfolio rides one move, however many bets it shows; a hedged long/short book reads near 0. The move is found from the stocks' correlations, so one very volatile stock can't pass for the market.
- **Optimized:** the lowest-risk portfolio of the same stocks that meets the fund's limits, scaled so the whole portfolio hits the volatility target. Its dollar positions and cash are listed. It never borrows: if the target can't be reached with the fund's capital, the report says so.
- **Left out of the risk measures:** positions set aside, such as options, with their share of capital.
- **Backtest:** each month, the covariance is re-estimated from the previous two years only, and three portfolios are rebuilt and held for the month: our constrained portfolio, unconstrained minimum variance and equal weight, all at the same volatility target. The report gives each one's realized volatility, maximum drawdown, Sharpe ratio, turnover and average number of bets, and checks the success criterion: lower volatility, a shallower drawdown and lower turnover than unconstrained minimum variance, at a similar or better Sharpe ratio.
- **Index rows** (with `--benchmark`): each index appears twice. **As is** is fully in the index throughout: what holding the market did. **At target** is the index scaled each month to the same volatility target as the portfolios, so its Sharpe ratio and drawdown compare like for like. An index is only measured, never part of the portfolios. Use a total-return series so dividends count on both sides: an ETF such as `SPY US` or `XIC CN` (the template adjusts it for dividends), or a total-return index such as `SPXT Index`, not `SPX Index`, which is price only.

## How it works

| Step | Module | What it does |
|---|---|---|
| M1 | `diversification.py` | Counts the effective number of bets, and the share of risk in the largest market-wide move |
| M2 | `covariance.py` | Daily returns from prices, then the covariance over the last two years, annualized |
| M3 | `optimizers.py` | Constrained minimum variance (the deliverable), plus unconstrained minimum variance and equal weight as benchmarks |
| M4 | `scaling.py` | Sizes a portfolio to its volatility target: how much capital goes in, how much stays in cash |
| M5 | `data.py` | Reads the price CSV, builds the Bloomberg price template, and makes synthetic prices for tests |
| M6 | `metrics.py`, `backtest.py` | The five backtest metrics, and the monthly walk-forward backtest |
| M7 | `report.py` | Reads the holdings (PORT export or CSV), runs the steps above and writes the report |

### Counting bets: minimum torsion and PCA

Both methods split the portfolio's risk into independent pieces and count how evenly the risk is spread across them (the exponential of its entropy). They differ in what the pieces are:

- **Minimum torsion** (the default) makes one piece per asset: the closest independent version of each holding. It is stable when the data changes slightly, and splitting one position across two copies doesn't inflate the count. Its blind spot is a market-wide move shared by everything, which it spreads across the pieces. That is why the report also shows the **largest-pattern share**. The position limit stops a single, highly correlated asset from passing the floor.
- **PCA** (`--bets-measure pca`) uses the data's main patterns as the pieces. It sees highly correlated assets as one bet, but its count can jump on small changes in the data, and it counts an evenly spread portfolio of correlated assets as about one bet. As a floor, that pushes the optimizer into long/short tilts. It's kept for comparison.

## Limitations and next steps

- **Options are left out** of the risk measures and the optimizer. Bringing them in through their delta-adjusted exposure to the underlying stock is a phase 2 item.
- **Short price histories shorten everything.** Every stock is compared on the same days, so one stock that listed recently (or has scattered early prices) limits the history for the whole portfolio. The holdings check only needs the last two years; the backtest needs two years before each month it tests, so it is the part most affected. Use `--exclude` to leave such a stock out of the backtest.
- **Markets close at different times.** A Japanese or European stock's daily price is taken hours before North America's close, which slightly understates how it moves with the others.
- **The covariance is the plain sample estimate.** A shrinkage estimate (Ledoit-Wolf) would be less noisy and is the first item on the backlog.
- **The backtest uses the fund's current holdings** as its universe, which is slightly optimistic: assets the fund dropped, or that were delisted, are missing.
- **Cash earns nothing** in the backtest, and turnover compares target weights month to month rather than measuring drift.
- **The PORT reader** is built for PORT's current export layout; if Bloomberg changes it, the reader needs updating.
- **Phase 2:** a local app (GUI) on top of the holdings check, and a live Bloomberg connection so prices don't need exporting by hand.

## Project layout

```
src/portfolio_optimizer/        the tool, one module per milestone
scripts/check_holdings.py       the holdings check a PM runs
scripts/demo.py                 the whole tool on made-up data
scripts/make_price_template.py  builds the Bloomberg price template from the holdings
tests/                          tests, all on synthetic data
data/                           Bloomberg exports and reports (git-ignored, never committed)
```
