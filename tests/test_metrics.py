"""Known-answer tests for the backtest metrics."""

import numpy as np
import pandas as pd
import pytest

from portfolio_optimizer.diversification import minimum_torsion_bets
from portfolio_optimizer.metrics import (
    max_drawdown,
    realized_bets,
    realized_volatility,
    sharpe_ratio,
    turnover,
)


def daily_returns(n=500, seed=0, mean=0.0004, vol=0.01):
    dates = pd.bdate_range("2024-01-01", periods=n)
    return pd.Series(np.random.default_rng(seed).normal(mean, vol, n), index=dates)


# Realized volatility

def test_volatility_matches_numpy():
    returns = daily_returns()
    expected = np.std(returns.to_numpy(), ddof=1) * np.sqrt(252)
    assert realized_volatility(returns) == pytest.approx(expected)


def test_constant_returns_have_no_volatility():
    assert realized_volatility(pd.Series([0.001] * 20)) == pytest.approx(0)


def test_doubling_returns_doubles_volatility():
    returns = daily_returns()
    assert realized_volatility(2 * returns) == pytest.approx(2 * realized_volatility(returns))


# Maximum drawdown

def test_drawdown_known_answer():
    # $1 grows to 1.10, falls to 0.55, recovers to 0.66: worst fall is 0.55 / 1.10 - 1 = -50%
    assert max_drawdown([0.10, -0.50, 0.20]) == pytest.approx(-0.50)


def test_returns_that_only_rise_have_no_drawdown():
    assert max_drawdown([0.01, 0.02, 0.005]) == pytest.approx(0)


def test_a_fall_on_day_one_counts():
    # The starting dollar is the first peak
    assert max_drawdown([-0.20, 0.05]) == pytest.approx(-0.20)


def test_drawdown_measures_from_the_highest_peak_so_far():
    # Up to 1.20, down to 0.90 (-25%), up to 1.08, down to 1.026 (-5%): the worst is -25%
    assert max_drawdown([0.20, -0.25, 0.20, -0.05]) == pytest.approx(-0.25)


# Sharpe ratio

def test_sharpe_known_answer_with_zero_risk_free():
    returns = daily_returns()
    expected = returns.mean() * 252 / (returns.std() * np.sqrt(252))
    assert sharpe_ratio(returns) == pytest.approx(expected)


def test_doubling_returns_leaves_sharpe_unchanged():
    returns = daily_returns()
    assert sharpe_ratio(2 * returns) == pytest.approx(sharpe_ratio(returns))


def test_risk_free_rate_is_taken_off_every_day():
    # Adding the daily risk-free rate to every return, and passing that rate, changes nothing
    returns = daily_returns()
    assert sharpe_ratio(returns + 0.03 / 252, risk_free=0.03) == pytest.approx(sharpe_ratio(returns))


def test_sharpe_of_constant_returns_raises():
    with pytest.raises(ValueError):
        sharpe_ratio(pd.Series([0.001] * 20))


# Turnover

def rebalances(rows, tickers=("A", "B")):
    dates = pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-29"][: len(rows)])
    return pd.DataFrame(rows, index=dates, columns=list(tickers))


def test_turnover_known_answer():
    # 50/50 to 40/60: 10% moved from A to B
    result = turnover(rebalances([[0.5, 0.5], [0.4, 0.6]]))
    assert result.tolist() == pytest.approx([0.10])


def test_identical_rows_have_no_turnover():
    assert turnover(rebalances([[0.5, 0.5], [0.5, 0.5]])).tolist() == pytest.approx([0.0])


def test_moving_cash_into_an_asset_counts():
    # 20% in A (80% cash) to 40% in A: 20% of capital traded
    result = turnover(rebalances([[0.2], [0.4]], tickers=("A",)))
    assert result.tolist() == pytest.approx([0.20])


def test_a_new_ticker_counts_from_zero():
    # C appears in the second row: 10% moved from A into C
    weights = pd.DataFrame(
        [{"A": 0.5, "B": 0.5}, {"A": 0.4, "B": 0.5, "C": 0.1}],
        index=pd.to_datetime(["2024-01-31", "2024-02-29"]),
    )
    assert turnover(weights).tolist() == pytest.approx([0.10])


def test_turnover_is_one_value_per_rebalance_after_the_first():
    weights = rebalances([[0.5, 0.5], [0.4, 0.6], [0.6, 0.4]])
    result = turnover(weights)
    assert list(result.index) == list(weights.index[1:])
    assert result.tolist() == pytest.approx([0.10, 0.20])


# Realized bets

def test_two_independent_equal_assets_at_50_50_are_two_bets():
    cov = pd.DataFrame(np.eye(2) * 0.04, index=["A", "B"], columns=["A", "B"])
    assert realized_bets(cov, pd.Series({"A": 0.5, "B": 0.5})) == pytest.approx(2)


def test_weights_are_matched_by_name_not_order():
    vols = np.array([0.20, 0.30, 0.15])
    corr = np.array([[1.0, 0.5, 0.1], [0.5, 1.0, 0.1], [0.1, 0.1, 1.0]])
    tickers = ["BMO", "TD", "GOLD"]
    cov = pd.DataFrame(np.outer(vols, vols) * corr, index=tickers, columns=tickers)
    in_order = pd.Series([0.3, 0.1, 0.6], index=tickers)
    shuffled = in_order[["GOLD", "BMO", "TD"]]
    assert realized_bets(cov, shuffled) == pytest.approx(realized_bets(cov, in_order))
    assert realized_bets(cov, in_order) == pytest.approx(minimum_torsion_bets(cov.to_numpy(), in_order.to_numpy()))


def test_cash_doesnt_change_the_count():
    cov = pd.DataFrame(np.eye(2) * 0.04, index=["A", "B"], columns=["A", "B"])
    full = realized_bets(cov, pd.Series({"A": 0.6, "B": 0.4}))
    scaled = realized_bets(cov, pd.Series({"A": 0.06, "B": 0.04}))   # 90% cash
    assert scaled == pytest.approx(full)


def test_tickers_not_held_count_as_zero():
    cov = pd.DataFrame(np.eye(3) * 0.04, index=["A", "B", "C"], columns=["A", "B", "C"])
    assert realized_bets(cov, pd.Series({"A": 0.5, "B": 0.5})) == pytest.approx(2)
