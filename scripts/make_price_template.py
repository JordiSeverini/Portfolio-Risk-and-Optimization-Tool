"""Build the Excel sheet that pulls prices from Bloomberg, from a fund's holdings export.

Example, from the project folder:

    python scripts/make_price_template.py --holdings data/port_export.xlsx
        --add "ABX CN Equity" --out data/price_template.xlsx

Takes every stock in the holdings (options and cash are skipped, as in the holdings
check), plus any tickers given with --add or in a proposed-trade file, and writes an
Excel file with the BDH formulas filled in. Open it on a Bloomberg Terminal, let the
prices load, then save it as CSV: that's the prices file for check_holdings.py.
"""

import argparse
import sys
from datetime import date

from portfolio_optimizer.data import price_template
from portfolio_optimizer.report import _full_ticker, read_holdings


def main(argv=None):
    parser = argparse.ArgumentParser(description="Excel template that pulls the holdings' prices from Bloomberg.")
    parser.add_argument("--holdings", required=True, help="holdings export (PORT .xlsx/.csv or ticker/weight CSV)")
    parser.add_argument("--proposed", help="holdings after a proposed trade: its tickers are added too")
    parser.add_argument("--add", action="append", default=[], metavar="TICKER",
                        help='an extra ticker to include, e.g. "ABX CN Equity" (repeat for more)')
    parser.add_argument("--start", default="20210101", help="first date, YYYYMMDD (default 20210101)")
    parser.add_argument("--end", default=date.today().strftime("%Y%m%d"), help="last date, YYYYMMDD (default today)")
    parser.add_argument("--currency", default="CAD", help="currency for every price (default CAD); 'none' to leave as is")
    parser.add_argument("--out", default="data/price_template.xlsx", help="where to write the Excel file")
    args = parser.parse_args(argv)

    # Capital doesn't matter here, only which tickers are held; 1 avoids needing it
    tickers = list(read_holdings(args.holdings, capital=1).weights.index)
    if args.proposed:
        tickers += list(read_holdings(args.proposed, capital=1).weights.index)
    tickers += [_full_ticker(t.strip()) for t in args.add if t.strip()]
    tickers = list(dict.fromkeys(tickers))

    currency = None if args.currency.lower() == "none" else args.currency
    price_template(tickers, args.out, args.start, args.end, currency=currency)
    print(f"Wrote {args.out} with {len(tickers)} tickers, {args.start} to {args.end}"
          + (f", prices in {currency}" if currency else "") + ".")
    print("Open it on a Bloomberg Terminal and follow the 'How to' sheet.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
