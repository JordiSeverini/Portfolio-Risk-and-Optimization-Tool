"""Known-answer tests for the data layer. No Terminal or internet needed: synthetic
prices, and small CSVs with made-up numbers written inside each test."""

import numpy as np
import pandas as pd
import pytest

from portfolio_optimizer.covariance import estimate_covariance
from portfolio_optimizer.data import get_daily_prices, load_csv_prices, synthetic_prices

TICKERS = ["BMO CN Equity", "TD CN Equity", "GOLD"]


def example_cov():
    """20%, 30% and 15% yearly volatility; the banks 0.5 correlated, gold 0.1 with each."""
    vols = np.array([0.20, 0.30, 0.15])
    corr = np.array([[1.0, 0.5, 0.1], [0.5, 1.0, 0.1], [0.1, 0.1, 1.0]])
    return pd.DataFrame(np.outer(vols, vols) * corr, index=TICKERS, columns=TICKERS)


SAMPLE_CSV = """Dates,BMO CN Equity,TD CN Equity,GOLD
2024-01-04,101.0,52.0,2050.5
2024-01-02,100.0,50.0,2040.0
2024-01-03,100.5,#N/A N/A,2045.0
2024-01-05,102.0,52.5,
"""


def write_csv(tmp_path, text=SAMPLE_CSV):
    path = tmp_path / "prices.csv"
    path.write_text(text)
    return path


# Synthetic prices

def test_synthetic_shape_and_format():
    prices = synthetic_prices(example_cov(), days=50, start_price=100.0)
    assert prices.shape == (51, 3)
    assert list(prices.columns) == TICKERS
    assert isinstance(prices.index, pd.DatetimeIndex)
    assert prices.index.is_monotonic_increasing
    assert (prices > 0).all().all()
    assert prices.iloc[0].tolist() == pytest.approx([100.0] * 3)


def test_synthetic_dates_are_business_days():
    prices = synthetic_prices(example_cov(), days=20, start="2024-01-01")
    assert (prices.index.day_of_week < 5).all()


def test_unlabelled_covariance_gets_default_names():
    prices = synthetic_prices(np.eye(2) * 0.04, days=5)
    assert list(prices.columns) == ["A0", "A1"]


def test_same_seed_same_prices_different_seed_different_prices():
    cov = example_cov()
    pd.testing.assert_frame_equal(synthetic_prices(cov, 30, seed=1), synthetic_prices(cov, 30, seed=1))
    assert not synthetic_prices(cov, 30, seed=1).equals(synthetic_prices(cov, 30, seed=2))


def test_synthetic_prices_recover_their_covariance():
    # The test that proves M5 and M2 fit together: prices made from a covariance,
    # run through estimate_covariance, give that covariance back
    cov = example_cov()
    prices = synthetic_prices(cov, days=100_000, seed=3)
    estimate = estimate_covariance(prices, window=100_000)
    np.testing.assert_allclose(estimate.to_numpy(), cov.to_numpy(), rtol=0.03, atol=2e-4)
    assert list(estimate.columns) == TICKERS


def test_too_few_days_raises():
    with pytest.raises(ValueError):
        synthetic_prices(example_cov(), days=0)


# CSV loading

def test_csv_loads_into_the_price_table(tmp_path):
    prices = load_csv_prices(write_csv(tmp_path))
    assert list(prices.columns) == TICKERS
    assert isinstance(prices.index, pd.DatetimeIndex)
    # Sorted oldest first, although the file isn't
    assert list(prices.index.strftime("%Y-%m-%d")) == ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    assert prices.loc["2024-01-04", "BMO CN Equity"] == pytest.approx(101.0)
    assert prices.dtypes.eq(float).all()


def test_empty_rows_at_the_end_are_skipped(tmp_path):
    # Excel can write rows of bare commas after the data when saving a CSV
    prices = load_csv_prices(write_csv(tmp_path, SAMPLE_CSV + ",,,\n,,,\n"))
    assert len(prices) == 4
    assert not prices.index.isna().any()


def test_bloomberg_missing_values_and_blanks_become_nan(tmp_path):
    prices = load_csv_prices(write_csv(tmp_path))
    assert np.isnan(prices.loc["2024-01-03", "TD CN Equity"])   # "#N/A N/A"
    assert np.isnan(prices.loc["2024-01-05", "GOLD"])           # empty cell


def test_other_bloomberg_error_text_also_becomes_nan(tmp_path):
    text = "Dates,BMO CN Equity\n2024-01-02,#N/A Field Not Applicable\n2024-01-03,100.0\n"
    prices = load_csv_prices(write_csv(tmp_path, text))
    assert np.isnan(prices.iloc[0, 0])
    assert prices.iloc[1, 0] == pytest.approx(100.0)


def test_text_that_isnt_a_price_raises(tmp_path):
    text = "Dates,BMO CN Equity\n2024-01-02,hello\n"
    with pytest.raises(ValueError, match="BMO CN Equity"):
        load_csv_prices(write_csv(tmp_path, text))


# Selecting tickers and dates

def test_get_daily_prices_selects_tickers_and_dates(tmp_path):
    prices = get_daily_prices(["GOLD", "BMO CN Equity"], "2024-01-03", "2024-01-04", write_csv(tmp_path))
    assert list(prices.columns) == ["GOLD", "BMO CN Equity"]
    assert list(prices.index.strftime("%Y-%m-%d")) == ["2024-01-03", "2024-01-04"]


def test_get_daily_prices_names_missing_tickers(tmp_path):
    with pytest.raises(ValueError, match="CNQ CN Equity"):
        get_daily_prices(["BMO CN Equity", "CNQ CN Equity"], "2024-01-01", "2024-12-31", write_csv(tmp_path))


def test_both_sources_give_the_same_kind_of_table(tmp_path):
    synthetic = synthetic_prices(example_cov(), days=3)
    from_csv = load_csv_prices(write_csv(tmp_path))
    assert isinstance(synthetic.index, pd.DatetimeIndex) and isinstance(from_csv.index, pd.DatetimeIndex)
    assert list(synthetic.columns) == list(from_csv.columns)
    assert synthetic.dtypes.eq(float).all() and from_csv.dtypes.eq(float).all()


def test_csv_prices_flow_into_the_covariance_estimate(tmp_path):
    # Real-shaped data end to end: synthetic prices saved as CSV, read back, then estimated
    prices = synthetic_prices(example_cov(), days=600, seed=4)
    path = tmp_path / "export.csv"
    prices.to_csv(path, index_label="Dates")
    loaded = load_csv_prices(path)
    np.testing.assert_allclose(loaded.to_numpy(), prices.to_numpy())
    cov = estimate_covariance(loaded)
    assert list(cov.columns) == TICKERS
