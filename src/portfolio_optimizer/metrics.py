"""Backtest metrics: the five measures reported for each portfolio (M6).

Inputs, as the backtest passes them:
- returns: a pandas Series of the portfolio's daily simple returns, dates as the
  index. 0.01 means +1%.
- weights: a pandas DataFrame, one row per rebalance date, one column per ticker.
  Each value is the position as a share of capital. A ticker missing from a row
  counts as 0; whatever a row doesn't add up to is cash.
- cov: a covariance table from estimate_covariance, tickers on both axes.

Every function returns a plain number, except turnover, which returns one value
per rebalance.
"""

import numpy as np
import pandas as pd

from portfolio_optimizer.diversification import minimum_torsion_bets

TRADING_DAYS_PER_YEAR = 252


def realized_volatility(returns):
    """How much returns actually varied, annualized.

    Standard deviation of daily returns (ddof=1, pandas' default) times sqrt(252).
    """
    returns = pd.Series(returns, dtype=float)
    return float(returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR))


def max_drawdown(returns):
    """The largest fall from a peak to a later low, as a negative fraction.

    -0.25 means a 25% fall; 0 means it never fell below a previous high. Grows
    1 dollar by the returns and counts the starting dollar as the first peak, so a
    fall on day one is caught.
    """
    returns = pd.Series(returns, dtype=float)
    wealth = (1 + returns).cumprod()
    peak = np.maximum(wealth.cummax(), 1.0)
    return float(min((wealth / peak - 1).min(), 0.0))


def sharpe_ratio(returns, risk_free=0.0):
    """Return above the risk-free rate, per unit of volatility, annualized.

    risk_free is a yearly rate (0.03 = 3%). Its daily share, risk_free / 252, is taken
    off every day's return. The ratio is the mean excess return times 252, divided by
    its standard deviation times sqrt(252). The rate to use is still to be agreed;
    until then the default stays 0.
    """
    excess = pd.Series(returns, dtype=float) - risk_free / TRADING_DAYS_PER_YEAR
    spread = excess.std()
    # Rounding leaves constant returns with a tiny non-zero spread, so allow for it
    if not spread > 1e-12:
        raise ValueError("returns don't vary, so the Sharpe ratio is undefined")
    return float(excess.mean() * TRADING_DAYS_PER_YEAR / (spread * np.sqrt(TRADING_DAYS_PER_YEAR)))


def turnover(weights):
    """How much is traded at each rebalance, as a share of capital.

    Adds a cash column (1 minus each row's total), then for each rebalance after the
    first takes half the sum of the absolute changes in every column, cash included.
    Moving 10% from A to B counts as 0.10; moving 20% from cash into A counts as 0.20.
    Returns a Series dated by rebalance; the backtest takes its average.
    """
    weights = pd.DataFrame(weights, dtype=float).fillna(0.0)
    holdings = weights.assign(_cash=1 - weights.sum(axis=1))
    return 0.5 * holdings.diff().abs().sum(axis=1).iloc[1:]


def realized_bets(cov, weights):
    """The M1 measurement on one rebalance's portfolio: number of independent bets.

    weights is one row of the weights table (a Series). It is lined up with the
    covariance by ticker name, not by position; tickers it doesn't hold count as 0.
    Cash doesn't change the count: the number of bets is the same when all weights
    are scaled.
    """
    cov = pd.DataFrame(cov)
    weights = pd.Series(weights, dtype=float).reindex(cov.index, fill_value=0.0)
    return minimum_torsion_bets(cov.to_numpy(), weights.to_numpy())
