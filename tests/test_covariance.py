"""Known-answer tests for the covariance estimate."""

import numpy as np
import pandas as pd
import pytest

from portfolio_optimizer.covariance import (
    TRADING_DAYS_PER_YEAR,
    daily_returns,
    estimate_covariance,
    sample_covariance,
)


def price_table(columns, start="2024-01-01"):
    """DataFrame of prices with business-day dates, one column per asset."""
    columns = {name: np.asarray(values, dtype=float) for name, values in columns.items()}
    days = len(next(iter(columns.values())))
    return pd.DataFrame(columns, index=pd.bdate_range(start, periods=days))


def random_returns(days, cov_daily, seed=0):
    """Synthetic daily returns drawn with a known covariance."""
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(np.zeros(len(cov_daily)), cov_daily, size=days)
    return pd.DataFrame(draws, columns=[f"A{i}" for i in range(len(cov_daily))])


# daily_returns

def test_returns_known_answer():
    prices = price_table({"RBC": [100, 110, 99], "TD": [50, 50, 55]})
    returns = daily_returns(prices)
    assert returns["RBC"].tolist() == pytest.approx([0.10, -0.10])
    assert returns["TD"].tolist() == pytest.approx([0.00, 0.10])


def test_dates_with_a_missing_price_are_dropped():
    prices = price_table({"RBC": [100, 110, np.nan, 121], "TD": [50, 50, 52, 55]})
    returns = daily_returns(prices)
    # The third date goes for both assets; RBC's last return spans the gap: 121 / 110 - 1
    assert len(returns) == 2
    assert returns["RBC"].iloc[-1] == pytest.approx(0.10)
    assert returns["TD"].iloc[-1] == pytest.approx(0.10)


def test_dates_out_of_order_are_sorted():
    prices = price_table({"RBC": [100, 110, 99], "TD": [50, 50, 55]})
    shuffled = prices.iloc[[2, 0, 1]]
    # check_freq=False: the shuffled table loses its "business days" label, the data is the same
    pd.testing.assert_frame_equal(daily_returns(shuffled), daily_returns(prices), check_freq=False)


def test_non_positive_price_is_rejected():
    with pytest.raises(ValueError):
        daily_returns(price_table({"RBC": [100, 0, 99]}))


# sample_covariance

def test_matches_numpy_on_the_last_window_days():
    returns = random_returns(800, np.diag([0.01**2, 0.02**2]))
    expected = np.cov(returns.tail(504).to_numpy(), rowvar=False) * TRADING_DAYS_PER_YEAR
    np.testing.assert_allclose(sample_covariance(returns, window=504).to_numpy(), expected)


def test_older_days_are_ignored():
    returns = random_returns(800, np.diag([0.01**2, 0.02**2]))
    changed = returns.copy()
    changed.iloc[:100] = 0.5  # wild values, but all before the window
    pd.testing.assert_frame_equal(sample_covariance(changed), sample_covariance(returns))


def test_returns_out_of_order_use_the_most_recent_days():
    returns = random_returns(800, np.diag([0.01**2, 0.02**2]))
    shuffled = returns.sample(frac=1, random_state=0)
    pd.testing.assert_frame_equal(sample_covariance(shuffled), sample_covariance(returns))


def test_recovers_a_known_covariance():
    # Two assets at 20% and 30% yearly volatility, correlation 0.5
    cov_yearly = np.array([[0.04, 0.03], [0.03, 0.09]])
    returns = random_returns(100_000, cov_yearly / TRADING_DAYS_PER_YEAR)
    estimate = sample_covariance(returns, window=100_000)
    np.testing.assert_allclose(estimate.to_numpy(), cov_yearly, rtol=0.03)


def test_output_is_labelled_and_symmetric():
    returns = random_returns(600, np.diag([1e-4, 2e-4, 3e-4]))
    cov = sample_covariance(returns)
    assert list(cov.index) == list(cov.columns) == ["A0", "A1", "A2"]
    np.testing.assert_allclose(cov.to_numpy(), cov.to_numpy().T)


def test_too_little_history_is_rejected():
    with pytest.raises(ValueError, match="504 days"):
        sample_covariance(random_returns(300, np.eye(2) * 1e-4))


def test_window_must_exceed_number_of_assets():
    with pytest.raises(ValueError, match="number of assets"):
        sample_covariance(random_returns(10, np.eye(5) * 1e-4), window=5)


# estimate_covariance

def test_prices_to_covariance_end_to_end():
    returns = random_returns(600, np.diag([1e-4, 4e-4]))
    prices = 100 * (1 + returns).cumprod()
    prices.loc[-1] = 100.0  # starting prices, one day before the first return
    prices = prices.sort_index()
    pd.testing.assert_frame_equal(estimate_covariance(prices), sample_covariance(returns))
