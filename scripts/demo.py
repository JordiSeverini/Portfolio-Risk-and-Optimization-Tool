"""Try the whole tool on made-up data: no Bloomberg Terminal or internet needed.

    python scripts/demo.py

Writes synthetic prices, a holdings file and a proposed trade to demo/, then runs the
same holdings check and backtest a portfolio manager would run on real exports.

The twelve stocks are invented. Their covariance comes from a simple factor model: one
market-wide move, one move per sector, and a part specific to each stock. Expected
returns are zero by construction, so the Sharpe ratios here are noise. What the demo
shows is how the risk measures, the limits and the backtest behave.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import check_holdings  # noqa: E402

from portfolio_optimizer.data import synthetic_prices  # noqa: E402

# ticker: (sector, sensitivity to the market, volatility specific to the stock)
STOCKS = {
    "BANKA CN Equity": ("Banks", 1.0, 0.12),
    "BANKB CN Equity": ("Banks", 1.1, 0.14),
    "BANKC US Equity": ("Banks", 1.2, 0.16),
    "OILA CN Equity": ("Energy", 1.0, 0.22),
    "OILB CN Equity": ("Energy", 1.2, 0.26),
    "OILC US Equity": ("Energy", 0.9, 0.20),
    "TECHA US Equity": ("Technology", 1.4, 0.24),
    "TECHB US Equity": ("Technology", 1.5, 0.30),
    "TECHC CN Equity": ("Technology", 1.3, 0.28),
    "UTILA CN Equity": ("Utilities", 0.4, 0.10),
    "UTILB CN Equity": ("Utilities", 0.5, 0.11),
    "UTILC US Equity": ("Utilities", 0.5, 0.12),
}
INDEX = "MARKET Index"
MARKET_VOL = 0.14
SECTOR_VOL = {"Banks": 0.10, "Energy": 0.18, "Technology": 0.14, "Utilities": 0.07}

# Shares of capital; what they don't add up to is cash
CURRENT = {
    "BANKA CN Equity": 0.14, "BANKB CN Equity": 0.12, "BANKC US Equity": 0.10,
    "OILA CN Equity": 0.08, "OILB CN Equity": 0.10, "TECHA US Equity": 0.14,
    "TECHB US Equity": 0.12, "TECHC CN Equity": -0.05, "UTILA CN Equity": 0.05,
}
# The trade: trim two banks to buy two more utilities
PROPOSED = CURRENT | {
    "BANKB CN Equity": 0.06, "BANKC US Equity": 0.04,
    "UTILB CN Equity": 0.06, "UTILC US Equity": 0.06,
}


def demo_covariance():
    """Annualized covariance of the twelve stocks and the index, from the factor model."""
    names = list(STOCKS) + [INDEX]
    market = np.array([STOCKS[t][1] for t in STOCKS] + [1.0])
    cov = np.outer(market, market) * MARKET_VOL**2
    for i, a in enumerate(STOCKS):
        for j, b in enumerate(STOCKS):
            if STOCKS[a][0] == STOCKS[b][0]:
                cov[i, j] += SECTOR_VOL[STOCKS[a][0]] ** 2
        cov[i, i] += STOCKS[a][2] ** 2
    cov[-1, -1] += 0.01**2   # the index is almost purely the market move
    return pd.DataFrame(cov, index=names, columns=names)


def main():
    folder = Path(__file__).parents[1] / "demo"
    folder.mkdir(exist_ok=True)

    prices = synthetic_prices(demo_covariance(), days=504 + 21 * 24, seed=0, start="2022-01-03")
    prices.to_csv(folder / "prices.csv", index_label="Dates")
    for name, weights in (("holdings", CURRENT), ("proposed", PROPOSED)):
        pd.Series(weights, name="Weight").to_csv(folder / f"{name}.csv", index_label="Ticker")

    return check_holdings.main([
        "--prices", str(folder / "prices.csv"),
        "--holdings", str(folder / "holdings.csv"),
        "--proposed", str(folder / "proposed.csv"),
        "--capital", "10000000", "--target", "0.08",
        "--min-bets", "8", "--max-position", "0.2", "--max-gross", "1.3",
        "--backtest", "--benchmark", INDEX,
    ])


if __name__ == "__main__":
    sys.exit(main())
