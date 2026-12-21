"""Tests for the walk-forward backtest, on synthetic prices.

A short window (60 days) and four assets keep the runs fast; the logic is the same
as with two years of data.
"""

import numpy as np
import pandas as pd
import pytest

from portfolio_optimizer.backtest import PORTFOLIOS, run_backtest, summary
from portfolio_optimizer.covariance import daily_returns
from portfolio_optimizer.data import synthetic_prices
from portfolio_optimizer.diversification import minimum_torsion_bets

TICKERS = ["BMO CN Equity", "TD CN Equity", "GOLD", "CNQ CN Equity"]
WINDOW = 60
LIMITS = dict(target_vol=0.05, min_bets=2, max_position=0.5, max_gross=1.5)


def example_prices(days=60 + 21 * 6, seed=0):
    vols = np.array([0.20, 0.25, 0.15, 0.30])
    corr = np.array([
        [1.0, 0.7, 0.1, 0.4],
        [0.7, 1.0, 0.1, 0.4],
        [0.1, 0.1, 1.0, 0.2],
        [0.4, 0.4, 0.2, 1.0],
    ])
    cov = pd.DataFrame(np.outer(vols, vols) * corr, index=TICKERS, columns=TICKERS)
    return synthetic_prices(cov, days=days, seed=seed, start="2024-01-01")


@pytest.fixture(scope="module")
def result():
    return run_backtest(example_prices(), window=WINDOW, **LIMITS)


def test_rebalances_on_the_first_trading_day_of_each_month(result):
    returns = daily_returns(example_prices())
    dates = list(result.weights["constrained"].index)
    for day in dates:
        same_month = returns.index[returns.index.to_period("M") == day.to_period("M")]
        assert day == same_month[0]
        # Enough history before each one
        assert (returns.index < day).sum() >= WINDOW
    assert len(dates) >= 5


def test_all_three_portfolios_are_built_every_month(result):
    assert list(result.returns.columns) == list(PORTFOLIOS)
    n_months = len(result.weights["constrained"])
    for name in PORTFOLIOS:
        assert len(result.weights[name]) == n_months
    assert result.notes == []


def test_no_look_ahead():
    # Scrambling prices from a rebalance date onward can't change that rebalance's weights,
    # or any earlier one: each estimate only uses returns before the month starts
    prices = example_prices()
    base = run_backtest(prices, window=WINDOW, **LIMITS)
    day = base.weights["constrained"].index[2]
    scrambled = prices.copy()
    later = scrambled.index >= day
    scrambled.loc[later] *= np.random.default_rng(9).uniform(0.5, 1.5, size=scrambled.loc[later].shape)
    changed = run_backtest(scrambled, window=WINDOW, **LIMITS)
    for name in PORTFOLIOS:
        before = base.weights[name].loc[:day]
        pd.testing.assert_frame_equal(changed.weights[name].loc[:day], before)


def test_every_portfolio_is_scaled_to_the_target(result):
    # Ex-ante: each portfolio's volatility, under the covariance it was built with, is the target
    for name in PORTFOLIOS:
        for day, w in result.weights[name].iterrows():
            cov = result.covariances[day].loc[w.index, w.index].to_numpy()
            assert np.sqrt(w.to_numpy() @ cov @ w.to_numpy()) == pytest.approx(LIMITS["target_vol"], rel=1e-6)


def test_constrained_limits_hold_every_month(result):
    for day, w in result.weights["constrained"].iterrows():
        mix = w / w.sum()                      # back from shares of capital to the mix
        assert mix.abs().max() <= LIMITS["max_position"] + 1e-6
        assert mix.abs().sum() <= LIMITS["max_gross"] + 1e-6
        cov = result.covariances[day].to_numpy()
        assert minimum_torsion_bets(cov, mix.to_numpy()) >= LIMITS["min_bets"] - 1e-6


def test_returns_follow_buy_and_hold(result):
    prices = example_prices()
    returns = daily_returns(prices)
    w = result.weights["equal_weight"].iloc[1]
    day = w.name
    month = returns.loc[returns.index.to_period("M") == day.to_period("M")]
    # First day: just the weighted asset returns (cash earns nothing)
    assert result.returns.loc[day, "equal_weight"] == pytest.approx(float(month.iloc[0] @ w))
    # Whole month: each position grows with its asset, cash stays flat
    growth = (1 + month).prod()
    expected = float((w * growth).sum() + (1 - w.sum()) - 1)
    held = (1 + result.returns.loc[month.index, "equal_weight"]).prod() - 1
    assert held == pytest.approx(expected)


def test_returns_cover_every_held_day_once(result):
    assert result.returns.index.is_unique
    assert result.returns.index.is_monotonic_increasing
    assert result.returns.index[0] == result.weights["constrained"].index[0]


def test_an_impossible_floor_holds_cash_and_is_noted():
    # Five bets from four assets can't be met, so the constrained portfolio holds cash
    result = run_backtest(example_prices(), window=WINDOW, **{**LIMITS, "min_bets": 5})
    assert (result.returns["constrained"] == 0).all()
    assert (result.weights["constrained"] == 0).all().all()
    assert len(result.notes) == len(result.weights["constrained"])
    assert all("constrained" in note for note in result.notes)
    # The benchmarks aren't affected
    assert (result.returns["equal_weight"] != 0).any()


def test_start_and_end_limit_the_months_held():
    prices = example_prices()
    full = run_backtest(prices, window=WINDOW, **LIMITS)
    months = full.weights["equal_weight"].index
    part = run_backtest(prices, window=WINDOW, start=months[1], end=months[3] - pd.Timedelta(days=1), **LIMITS)
    assert list(part.weights["equal_weight"].index) == list(months[1:3])
    assert part.returns.index.max() < months[3]


def test_too_little_history_raises():
    with pytest.raises(ValueError):
        run_backtest(example_prices(days=40), window=WINDOW, **LIMITS)


def test_summary_has_the_five_metrics_for_each_portfolio(result):
    table = summary(result)
    assert list(table.index) == list(PORTFOLIOS)
    assert list(table.columns) == ["volatility", "max_drawdown", "sharpe", "turnover", "realized_bets"]
    assert (table["max_drawdown"] <= 0).all()
    assert (table["turnover"] >= 0).all()
    # The constrained portfolio met its own floor on average
    assert table.loc["constrained", "realized_bets"] >= LIMITS["min_bets"] - 1e-6


# Market indices measured alongside the portfolios

INDEX = "CNQ CN Equity"   # stands in for an index such as "SPY US Equity"
STOCKS = [t for t in TICKERS if t != INDEX]


@pytest.fixture(scope="module")
def with_index():
    return run_backtest(example_prices(), window=WINDOW, benchmarks=[INDEX], **LIMITS)


def test_index_rows_are_added_after_the_portfolios(with_index):
    assert list(with_index.returns.columns) == list(PORTFOLIOS) + ["CNQ CN (as is)", "CNQ CN (at target)"]
    assert with_index.benchmarks == ["CNQ CN (as is)", "CNQ CN (at target)"]


def test_index_never_enters_the_portfolios(with_index):
    # Same portfolios as a run on the stocks alone
    alone = run_backtest(example_prices()[STOCKS], window=WINDOW, **LIMITS)
    for name in PORTFOLIOS:
        assert list(with_index.weights[name].columns) == STOCKS
        pd.testing.assert_frame_equal(with_index.weights[name], alone.weights[name])
    for cov in with_index.covariances.values():
        assert INDEX not in cov.columns


def test_index_as_is_earns_the_index_return(with_index):
    returns = daily_returns(example_prices())[INDEX]
    held = with_index.returns["CNQ CN (as is)"]
    np.testing.assert_allclose(held.to_numpy(), returns.loc[held.index].to_numpy(), atol=1e-12)
    assert (with_index.weights["CNQ CN (as is)"][INDEX] == 1.0).all()


def test_index_at_target_is_scaled_down_to_the_target(with_index):
    # CNQ runs at about 30% a year against a 5% target: roughly a sixth goes in, never more than all of it
    w = with_index.weights["CNQ CN (at target)"][INDEX]
    assert ((w > 0) & (w <= 1)).all()
    assert w.mean() == pytest.approx(0.05 / 0.30, rel=0.35)
    table = summary(with_index)
    assert table.loc["CNQ CN (at target)", "volatility"] < table.loc["CNQ CN (as is)", "volatility"]


def test_summary_leaves_bets_empty_for_an_index(with_index):
    table = summary(with_index)
    assert np.isnan(table.loc["CNQ CN (as is)", "realized_bets"])
    assert np.isnan(table.loc["CNQ CN (at target)", "realized_bets"])
    assert table.loc["CNQ CN (as is)", "turnover"] == pytest.approx(0.0)
    assert not np.isnan(table.loc["constrained", "realized_bets"])


def test_unknown_index_raises():
    with pytest.raises(ValueError, match="SPY US Equity"):
        run_backtest(example_prices(), window=WINDOW, benchmarks=["SPY US Equity"], **LIMITS)
