"""Known-answer tests for scaling a portfolio to its volatility target."""

import numpy as np
import pandas as pd
import pytest

from portfolio_optimizer.scaling import scale_to_target

TICKERS = ["BMO CN Equity", "TD CN Equity", "GOLD"]


def example():
    """Three assets: 20%, 22% and 15% volatility; the banks 0.8 correlated, gold 0.2 with each."""
    vols = np.array([0.20, 0.22, 0.15])
    corr = np.array([[1.0, 0.8, 0.2], [0.8, 1.0, 0.2], [0.2, 0.2, 1.0]])
    cov = pd.DataFrame(np.outer(vols, vols) * corr, index=TICKERS, columns=TICKERS)
    weights = pd.Series([0.3, 0.1, 0.6], index=TICKERS)
    return weights, cov


def portfolio_vol(positions, cov, capital):
    """Volatility of the whole portfolio, cash included: positions as shares of capital."""
    p = positions.to_numpy() / capital
    return float(np.sqrt(p @ np.asarray(cov) @ p))


def test_known_answer_ten_percent_mix_two_percent_target():
    # One asset with 10% volatility and a 2% target: invest 20%, keep 80% in cash
    result = scale_to_target([1.0], [[0.01]], target_vol=0.02, capital=10_000_000)
    assert result.share_invested == pytest.approx(0.2)
    assert result.positions.iloc[0] == pytest.approx(2_000_000)
    assert result.cash == pytest.approx(8_000_000)
    assert result.volatility == pytest.approx(0.02)
    assert not result.capped
    assert result.limited_by is None


@pytest.mark.parametrize("target", [0.01, 0.02, 0.05, 0.10])
def test_whole_portfolio_volatility_equals_target(target):
    weights, cov = example()
    result = scale_to_target(weights, cov, target_vol=target, capital=5_000_000)
    assert result.volatility == pytest.approx(target)
    # Measured directly from the dollar positions, not taken from the result
    assert portfolio_vol(result.positions, cov, 5_000_000) == pytest.approx(target)


def test_invested_plus_cash_equals_capital():
    weights, cov = example()
    result = scale_to_target(weights, cov, target_vol=0.03, capital=5_000_000)
    assert result.positions.sum() + result.cash == pytest.approx(5_000_000)


def test_mix_keeps_its_proportions():
    weights, cov = example()
    result = scale_to_target(weights, cov, target_vol=0.03, capital=5_000_000)
    invested = result.positions / result.positions.sum()
    assert invested.to_numpy() == pytest.approx(weights.to_numpy())


def test_positions_keep_the_asset_names():
    weights, cov = example()
    result = scale_to_target(weights, cov, target_vol=0.03, capital=1_000_000)
    assert list(result.positions.index) == TICKERS


def test_labels_are_matched_by_name_not_order():
    weights, cov = example()
    shuffled = cov.loc[TICKERS[::-1], TICKERS[::-1]]
    a = scale_to_target(weights, cov, target_vol=0.03, capital=1_000_000)
    b = scale_to_target(weights, shuffled, target_vol=0.03, capital=1_000_000)
    pd.testing.assert_series_equal(a.positions, b.positions)


def test_shorts_scale_like_longs():
    # 125% long, 25% short: the short position is scaled by the same share
    weights = pd.Series([1.25, -0.25], index=["A", "B"])
    cov = pd.DataFrame([[0.04, 0.03], [0.03, 0.09]], index=["A", "B"], columns=["A", "B"])
    result = scale_to_target(weights, cov, target_vol=0.02, capital=1_000_000)
    assert result.positions["B"] < 0
    assert result.positions["A"] / result.positions["B"] == pytest.approx(-5)
    assert result.volatility == pytest.approx(0.02)


def test_exposure_cap_holds_and_reports_the_lower_volatility():
    # Mix of two independent 10% assets, 125% long and 25% short: 150% gross per unit
    # invested, and about 12.7% volatility. A 12% target needs 94% of capital invested,
    # which is 141% gross. A 1.2x cap stops it at 1.2 / 1.5 = 80% invested.
    weights = pd.Series([1.25, -0.25], index=["A", "B"])
    cov = pd.DataFrame(np.diag([0.01, 0.01]), index=["A", "B"], columns=["A", "B"])
    mix_vol = np.sqrt(1.25**2 * 0.01 + 0.25**2 * 0.01)
    result = scale_to_target(weights, cov, target_vol=0.12, capital=1_000_000, max_exposure=1.2)
    assert result.capped
    assert result.limited_by == "exposure cap"
    assert result.positions.abs().sum() == pytest.approx(1_200_000)
    assert result.share_invested == pytest.approx(0.8)
    assert result.volatility == pytest.approx(0.8 * mix_vol)
    assert result.volatility < 0.12


def test_exposure_cap_that_doesnt_bind_changes_nothing():
    weights, cov = example()
    free = scale_to_target(weights, cov, target_vol=0.03, capital=1_000_000)
    capped = scale_to_target(weights, cov, target_vol=0.03, capital=1_000_000, max_exposure=1.0)
    assert not capped.capped
    assert capped.limited_by is None
    pd.testing.assert_series_equal(free.positions, capped.positions)


def test_no_borrowing_when_the_target_is_above_the_mix_volatility():
    # A 20% target on a 10% mix would need 2x capital. It invests all of it instead,
    # keeps no cash, and reports the 10% it actually reaches.
    result = scale_to_target([1.0], [[0.01]], target_vol=0.20, capital=1_000_000)
    assert result.share_invested == pytest.approx(1)
    assert result.positions.iloc[0] == pytest.approx(1_000_000)
    assert result.cash == pytest.approx(0)
    assert result.volatility == pytest.approx(0.10)
    assert result.capped
    assert result.limited_by == "capital"


def test_target_exactly_at_the_mix_volatility_invests_everything():
    result = scale_to_target([1.0], [[0.01]], target_vol=0.10, capital=1_000_000)
    assert result.share_invested == pytest.approx(1)
    assert result.cash == pytest.approx(0)
    assert not result.capped


@pytest.mark.parametrize("kwargs", [
    pytest.param(dict(target_vol=0, capital=1_000_000), id="zero-target"),
    pytest.param(dict(target_vol=0.02, capital=0), id="zero-capital"),
    pytest.param(dict(target_vol=0.02, capital=1_000_000, max_exposure=0), id="zero-cap"),
])
def test_invalid_inputs_raise(kwargs):
    weights, cov = example()
    with pytest.raises(ValueError):
        scale_to_target(weights, cov, **kwargs)


def test_weights_that_dont_add_to_one_raise():
    weights, cov = example()
    with pytest.raises(ValueError):
        scale_to_target(weights * 2, cov, target_vol=0.02, capital=1_000_000)
