"""Walk-forward backtest (M6): replay history the way the fund would run the tool.

Once a month:
1. Take the previous `window` days of returns, using data up to the day before the
   month starts only. Nothing from the future can leak in.
2. Estimate the covariance (M2).
3. Build each portfolio (M3) and scale it to the volatility target (M4).
4. Hold it for the month, buy and hold, and record its daily returns.
5. Record its weights at the rebalance, so turnover can be measured.
6. Move forward a month and repeat.

Three portfolios are compared:
- "constrained": our constrained minimum variance (the deliverable)
- "min_variance": unconstrained minimum variance (benchmark)
- "equal_weight": 1/N (benchmark)
All three are scaled to the same volatility target, so they're compared on equal risk.

Optionally, market indices (e.g. "SPY US Equity") are measured alongside them, two ways:
- "<index> (as is)": 100% in the index all the time, what holding the market did
- "<index> (at target)": the index scaled each month to the same volatility target,
  the same way as the portfolios, so the comparison is on equal risk
An index is only measured: it never enters the portfolios or their covariance.

Weights are shares of capital, after scaling. Whatever they don't add up to is cash,
which earns nothing here.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from portfolio_optimizer.covariance import daily_returns, sample_covariance
from portfolio_optimizer.metrics import max_drawdown, realized_bets, realized_volatility, sharpe_ratio, turnover
from portfolio_optimizer.optimizers import InfeasibleLimits, constrained_min_variance, equal_weight, min_variance
from portfolio_optimizer.scaling import scale_to_target

PORTFOLIOS = ("constrained", "min_variance", "equal_weight")


@dataclass
class BacktestResult:
    """What the backtest produces.

    returns: daily returns, one column per portfolio, dates as the index.
    weights: for each portfolio, a table with one row per rebalance date and one
        column per ticker: each position as a share of capital.
    covariances: the covariance used at each rebalance date, keyed by date.
    notes: anything unusual, e.g. a month where a portfolio couldn't be built.
    benchmarks: the names of the index rows (as is and at target), if any.
    """

    returns: pd.DataFrame
    weights: dict
    covariances: dict
    notes: list
    benchmarks: list = field(default_factory=list)


def run_backtest(prices, *, target_vol, min_bets, max_position, max_gross,
                 window=504, bets_measure="torsion", start=None, end=None, benchmarks=()):
    """Run the monthly walk-forward backtest on a price table from M5.

    - target_vol: every portfolio's volatility target, in the covariance's units
      (annualized), e.g. 0.05.
    - min_bets, max_position, max_gross, bets_measure: the constrained portfolio's
      limits, as in constrained_min_variance.
    - window: days of returns used for each covariance estimate (504 = about 2 years).
    - start, end: optional dates limiting the months that are held. A final stretch
      can be kept out of a run this way and used only once at the end, so settings
      aren't tuned until the results look good.

    The first month held is the first one with at least `window` days of returns
    before it. If a portfolio can't be built in some month (for example, no portfolio
    meets the constrained limits), it keeps its previous weights, or holds cash if it
    has none yet, and the month is listed in notes.

    benchmarks: columns of `prices` that are market indices, measured alongside the
    portfolios (see the module notes) but never part of them. Their dates are shared
    with the stocks, so an index with missing prices shortens the history too.
    """
    benchmarks = list(benchmarks)
    missing = [b for b in benchmarks if b not in prices.columns]
    if missing:
        raise ValueError(f"benchmarks not in the prices: {', '.join(missing)}")
    stocks = [c for c in prices.columns if c not in benchmarks]
    returns = daily_returns(prices)
    months = _rebalance_dates(returns, window, start, end)
    if not months:
        raise ValueError(f"no month in the period has {window} days of returns before it")

    def build(name, cov):
        if name == "constrained":
            return constrained_min_variance(cov, min_bets=min_bets, max_position=max_position,
                                            max_gross=max_gross, bets_measure=bets_measure)
        if name == "min_variance":
            return min_variance(cov)
        return equal_weight(len(cov))

    index_rows = [(b, f"{_short(b)} (as is)", f"{_short(b)} (at target)") for b in benchmarks]
    names = list(PORTFOLIOS) + [n for _, as_is, scaled in index_rows for n in (as_is, scaled)]
    held = {name: [] for name in names}       # daily returns, month by month
    weights = {name: [] for name in names}    # rebalance weights, one Series per month
    covariances, notes = {}, []
    end = pd.Timestamp(end) if end is not None else None

    for day in months:
        # Estimate from returns before the month starts only
        full = sample_covariance(returns.loc[returns.index < day], window)
        cov = full.loc[stocks, stocks]
        covariances[day] = cov

        # This month's returns, up to `end`
        month = returns.loc[returns.index.to_period("M") == day.to_period("M")]
        if end is not None:
            month = month.loc[month.index <= end]

        for name in PORTFOLIOS:
            try:
                mix = pd.Series(build(name, cov.to_numpy()), index=cov.columns)
                w = scale_to_target(mix, cov, target_vol=target_vol, capital=1.0).positions
            except (InfeasibleLimits, ValueError) as err:
                if weights[name]:
                    w = weights[name][-1]
                    notes.append(f"{day.date()} {name}: {err}. Kept the previous weights.")
                else:
                    w = pd.Series(0.0, index=cov.columns)
                    notes.append(f"{day.date()} {name}: {err}. Held cash.")
            weights[name].append(w.rename(day))
            held[name].append(_buy_and_hold(w, month))

        for b, as_is, scaled in index_rows:
            all_in = pd.Series([1.0], index=[b])
            at_target = scale_to_target(all_in, full.loc[[b], [b]], target_vol=target_vol, capital=1.0).positions
            for name, w in ((as_is, all_in), (scaled, at_target)):
                weights[name].append(w.rename(day))
                held[name].append(_buy_and_hold(w, month))

    return BacktestResult(
        returns=pd.DataFrame({name: pd.concat(held[name]) for name in names}),
        weights={name: pd.DataFrame(weights[name]) for name in names},
        covariances=covariances,
        notes=notes,
        benchmarks=names[len(PORTFOLIOS):],
    )


def summary(result, risk_free=0.0):
    """The five metrics for each portfolio, one row per portfolio.

    turnover and realized_bets are averages over the rebalances. realized_bets is
    measured with the covariance each portfolio was built from (did it meet its own
    floor?). The Sharpe ratio is left empty for a portfolio whose returns never vary,
    e.g. one that held cash throughout. Bets are left empty for an index: it's one
    asset, so it always counts as one bet.
    """
    rows = {}
    for name in result.returns.columns:
        r = result.returns[name]
        w = result.weights[name]
        try:
            sharpe = sharpe_ratio(r, risk_free)
        except ValueError:
            sharpe = np.nan
        if name in result.benchmarks:
            bets = []
        else:
            bets = [realized_bets(result.covariances[day], w.loc[day])
                    for day in w.index if w.loc[day].abs().sum() > 0]
        rows[name] = {
            "volatility": realized_volatility(r),
            "max_drawdown": max_drawdown(r),
            "sharpe": sharpe,
            "turnover": float(turnover(w).mean()) if len(w) > 1 else np.nan,
            "realized_bets": float(np.mean(bets)) if bets else np.nan,
        }
    return pd.DataFrame(rows).T


def _short(ticker):
    """'SPY US Equity' -> 'SPY US': the yellow key is dropped to keep the table narrow."""
    parts = ticker.split()
    return " ".join(parts[:-1]) if len(parts) > 1 and parts[-1].lower() in ("equity", "index") else ticker


def _rebalance_dates(returns, window, start, end):
    """First trading day of each month in [start, end] with at least `window` days of returns before it."""
    dates = returns.index
    firsts = pd.Series(dates, index=dates).groupby(dates.to_period("M")).first()
    months = []
    for day in firsts:
        if start is not None and day < pd.Timestamp(start):
            continue
        if end is not None and day > pd.Timestamp(end):
            continue
        if (dates < day).sum() >= window:
            months.append(day)
    return months


def _buy_and_hold(weights, month_returns):
    """Daily returns of a portfolio set to `weights` (shares of capital) and left alone for the month.

    Each position grows with its own asset; cash stays flat. The portfolio's daily
    return is the change in its total value.
    """
    if month_returns.empty:
        return pd.Series(dtype=float)
    growth = (1 + month_returns[weights.index]).cumprod()
    values = growth.mul(weights, axis=1)
    total = values.sum(axis=1) + (1 - weights.sum())
    return total / total.shift(1, fill_value=1.0) - 1
