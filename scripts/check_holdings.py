"""Run the holdings check on Bloomberg exports, without writing any code.

Example, from the project folder:

    python scripts/check_holdings.py --prices data/exampleprices.csv --holdings data/example.xlsx
        --target 0.05 --min-bets 4 --max-position 0.3 --max-gross 1.5

Add --proposed data/example_trade.xlsx to measure a proposed trade, and --backtest to
add the backtest of the approach (takes longer). --exclude "NEWCO US" leaves a stock with
a short or patchy price history out of the backtest only, and --benchmark "SPY US" adds a
market index to the backtest for comparison (it must be in the price file). Prints the report, saves it as
a text file, and saves the weights table as a CSV, both next to the holdings file.
"""

import argparse
import sys
from pathlib import Path

from portfolio_optimizer.backtest import run_backtest, summary
from portfolio_optimizer.data import load_csv_prices
from portfolio_optimizer.report import (FundSettings, _full_ticker, _key, _tidy, format_report,
                                        holdings_check, read_holdings)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Holdings check: current vs proposed vs optimized portfolio.")
    parser.add_argument("--prices", required=True, help="daily price export from Bloomberg (CSV)")
    parser.add_argument("--holdings", required=True, help="current holdings: PORT export or ticker/weight CSV")
    parser.add_argument("--proposed", help="holdings after a proposed trade, same format (optional)")
    parser.add_argument("--capital", type=float,
                        help="fund capital in dollars, cash included (taken from a PORT export's Total row if left out)")
    parser.add_argument("--target", type=float, required=True, help="volatility target, e.g. 0.05 for 5%%")
    parser.add_argument("--min-bets", type=float, required=True, help="diversification floor")
    parser.add_argument("--max-position", type=float, required=True, help="largest position, e.g. 0.3")
    parser.add_argument("--max-gross", type=float, required=True, help="exposure cap, e.g. 1.5")
    parser.add_argument("--window", type=int, default=504, help="days of returns for the covariance (default 504)")
    parser.add_argument("--bets-measure", choices=("torsion", "pca"), default="torsion")
    parser.add_argument("--backtest", action="store_true", help="add the backtest summary (takes longer)")
    parser.add_argument("--risk-free", type=float, default=0.0, help="yearly risk-free rate for the Sharpe ratio")
    parser.add_argument("--exclude", action="append", default=[], metavar="TICKER",
                        help="leave this stock out of the backtest only, e.g. one with a short or patchy "
                             "price history (repeat for more)")
    parser.add_argument("--benchmark", action="append", default=[], metavar="TICKER",
                        help="market index to compare in the backtest, e.g. \"SPY US\" (must be in the "
                             "price file; repeat for more)")
    args = parser.parse_args(argv)
    for option in ("exclude", "benchmark"):
        if getattr(args, option) and not args.backtest:
            parser.error(f"--{option} only applies to the backtest: add --backtest")

    current = read_holdings(args.holdings, args.capital)
    capital = args.capital or current.capital
    if not capital:
        parser.error("the holdings file doesn't give the fund's capital: pass --capital")
    proposed = read_holdings(args.proposed, capital) if args.proposed else None

    settings = FundSettings(
        target_vol=args.target, capital=capital, min_bets=args.min_bets,
        max_position=args.max_position, max_gross=args.max_gross,
        window=args.window, bets_measure=args.bets_measure,
    )
    prices = load_csv_prices(args.prices)

    report = holdings_check(prices, current.weights, settings,
                            proposed.weights if proposed else None, set_aside=current.set_aside)
    if current.info:
        report.notes.insert(0, "Holdings export: " + ", ".join(f"{k} {v}" for k, v in current.info.items()))

    backtest_table = None
    if args.backtest:
        tickers = list(report.weights.index)
        # "NEWCO US" and "NEWCO US Equity" both match, ignoring case and spacing
        held = {_key(t): t for t in tickers}
        excluded, unknown = [], []
        for name in args.exclude:
            match = held.get(_key(name)) or held.get(_key(_full_ticker(_tidy(name))))
            if match:
                excluded.append(match)
            else:
                unknown.append(name)
        if unknown:
            parser.error(f"--exclude: not in the holdings: {', '.join(unknown)}")
        tickers = [t for t in tickers if t not in excluded]

        # Indices are matched to the price file's names like holdings: "SPY US" finds "SPY US Equity"
        columns = {_key(c): c for c in prices.columns}
        benchmarks, unknown = [], []
        for name in args.benchmark:
            match = columns.get(_key(name)) or columns.get(_key(_full_ticker(_tidy(name))))
            if match is None:
                unknown.append(name)
            elif match in held.values():
                parser.error(f"--benchmark: {name} is one of the holdings; pick an index the fund doesn't hold")
            elif match not in benchmarks:
                benchmarks.append(match)
        if unknown:
            parser.error(f"--benchmark: not in {args.prices}: {', '.join(unknown)}. "
                         "Add it to the price template with --add and export the prices again.")

        result = run_backtest(
            prices[tickers + benchmarks], target_vol=settings.target_vol, min_bets=settings.min_bets,
            max_position=settings.max_position, max_gross=settings.max_gross,
            window=settings.window, bets_measure=settings.bets_measure, benchmarks=benchmarks,
        )
        backtest_table = summary(result, risk_free=args.risk_free)
        report.notes.extend(result.notes)
        if excluded:
            report.notes.append(f"Left out of the backtest only: {', '.join(excluded)}.")

    text = format_report(report, backtest_table)
    print(text)

    holdings_path = Path(args.holdings)
    report_path = holdings_path.with_name(holdings_path.stem + "_report.txt")
    weights_path = holdings_path.with_name(holdings_path.stem + "_weights.csv")
    report_path.write_text(text, encoding="utf-8")
    report.weights.to_csv(weights_path, index_label="ticker")
    print(f"\nSaved {report_path} and {weights_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
