"""Tests for the holdings check (M7), on synthetic prices and small files written in each test."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from portfolio_optimizer.diversification import largest_pattern_share, minimum_torsion_bets
from portfolio_optimizer.covariance import estimate_covariance
from portfolio_optimizer.data import synthetic_prices
from portfolio_optimizer.report import FundSettings, format_report, holdings_check, load_holdings, success_criterion

TICKERS = ["BMO CN Equity", "TD CN Equity", "GOLD", "CNQ CN Equity"]
WINDOW = 60
CAPITAL = 1_000_000
SETTINGS = FundSettings(target_vol=0.05, capital=CAPITAL, min_bets=2, max_position=0.5, max_gross=1.5, window=WINDOW)


def example_prices(days=WINDOW + 21 * 4, seed=0):
    vols = np.array([0.20, 0.25, 0.15, 0.30])
    corr = np.array([
        [1.0, 0.7, 0.1, 0.4],
        [0.7, 1.0, 0.1, 0.4],
        [0.1, 0.1, 1.0, 0.2],
        [0.4, 0.4, 0.2, 1.0],
    ])
    cov = pd.DataFrame(np.outer(vols, vols) * corr, index=TICKERS, columns=TICKERS)
    return synthetic_prices(cov, days=days, seed=seed, start="2024-01-01")


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return path


PORT_EXPORT = """Security,Position,Market Value,% Weight
BMO CN Equity,1850,"250,000",41.7
TD CN Equity,2700,"200,000",33.3
GOLD,80,"150,000",25.0
CAD Curncy,,"400,000",
Total,,"1,000,000",100
"""


# Loading holdings

def test_port_export_uses_market_value_over_capital(tmp_path):
    weights = load_holdings(write(tmp_path, "port.csv", PORT_EXPORT), capital=CAPITAL)
    assert weights.to_dict() == pytest.approx({"BMO CN Equity": 0.25, "TD CN Equity": 0.20, "GOLD": 0.15})
    # The cash line and the total line are skipped: cash is what's left
    assert 1 - weights.sum() == pytest.approx(0.40)


def test_simple_ticker_weight_csv(tmp_path):
    weights = load_holdings(write(tmp_path, "h.csv", "Ticker,Weight\nBMO CN Equity,0.25\nGOLD,0.15\n"), CAPITAL)
    assert weights.to_dict() == pytest.approx({"BMO CN Equity": 0.25, "GOLD": 0.15})


def test_percentage_weights_are_divided_by_100(tmp_path):
    weights = load_holdings(write(tmp_path, "h.csv", "Ticker,% Weight\nBMO CN Equity,25\nGOLD,15\n"), CAPITAL)
    assert weights.to_dict() == pytest.approx({"BMO CN Equity": 0.25, "GOLD": 0.15})


def test_numbers_with_brackets_dollars_and_duplicates(tmp_path):
    text = 'Security,Market Value\nBMO CN Equity,"$100,000"\nTD CN Equity,"(50,000)"\nBMO CN Equity,"$50,000"\n'
    weights = load_holdings(write(tmp_path, "h.csv", text), CAPITAL)
    assert weights.to_dict() == pytest.approx({"BMO CN Equity": 0.15, "TD CN Equity": -0.05})


def test_holdings_above_capital_raise(tmp_path):
    with pytest.raises(ValueError, match="capital"):
        load_holdings(write(tmp_path, "port.csv", PORT_EXPORT), capital=100_000)


def test_file_without_value_or_weight_column_raises(tmp_path):
    with pytest.raises(ValueError, match="no market value or weight column"):
        load_holdings(write(tmp_path, "h.csv", "Ticker,Shares\nBMO CN Equity,100\n"), CAPITAL)


# The check

CURRENT = pd.Series({"BMO CN Equity": 0.25, "TD CN Equity": 0.20, "GOLD": 0.15})
PROPOSED = pd.Series({"BMO CN Equity": 0.25, "TD CN Equity": 0.15, "GOLD": 0.15, "CNQ CN Equity": 0.05})


@pytest.fixture(scope="module")
def report():
    return holdings_check(example_prices(), CURRENT, SETTINGS, PROPOSED)


def test_measures_match_the_m1_to_m4_functions(report):
    tickers = list(report.weights.index)
    cov = estimate_covariance(example_prices()[tickers], window=WINDOW).to_numpy()
    w = report.weights["current"].to_numpy()
    assert report.summary.loc["volatility", "current"] == pytest.approx(np.sqrt(w @ cov @ w))
    assert report.summary.loc["bets", "current"] == pytest.approx(minimum_torsion_bets(cov, w))
    assert report.summary.loc["largest_pattern_share", "current"] == pytest.approx(largest_pattern_share(cov, w))


def test_cash_is_reported(report):
    assert report.summary.loc["invested", "current"] == pytest.approx(0.60)
    assert report.summary.loc["cash", "current"] == pytest.approx(0.40)
    assert report.summary.loc["cash $", "current"] == pytest.approx(400_000)


def test_more_cash_same_bets_lower_volatility():
    half = holdings_check(example_prices(), CURRENT / 2, SETTINGS)
    full = holdings_check(example_prices(), CURRENT, SETTINGS)
    assert half.summary.loc["bets", "current"] == pytest.approx(full.summary.loc["bets", "current"])
    assert half.summary.loc["volatility", "current"] == pytest.approx(full.summary.loc["volatility", "current"] / 2)


def test_optimized_meets_the_limits_and_the_target(report):
    w = report.weights["optimized"]
    mix = w / w.sum()
    assert mix.abs().max() <= SETTINGS.max_position + 1e-6
    assert mix.abs().sum() <= SETTINGS.max_gross + 1e-6
    assert report.summary.loc["bets", "optimized"] >= SETTINGS.min_bets - 1e-6
    assert report.summary.loc["volatility", "optimized"] == pytest.approx(SETTINGS.target_vol)
    assert report.optimized.positions.sum() + report.optimized.cash == pytest.approx(CAPITAL)


def test_changes_count_new_tickers_from_zero(report):
    assert report.weights.loc["CNQ CN Equity", "current"] == 0
    assert report.weights.loc["CNQ CN Equity", "proposed change"] == pytest.approx(0.05)
    assert report.weights.loc["TD CN Equity", "proposed change"] == pytest.approx(-0.05)
    assert report.weights.loc["TD CN Equity", "proposed change $"] == pytest.approx(-50_000)


def test_proposed_is_optional():
    report = holdings_check(example_prices(), CURRENT, SETTINGS)
    assert list(report.summary.columns) == ["current", "optimized"]


def test_tickers_match_the_price_file_ignoring_case_and_spacing():
    messy = pd.Series({"bmo  cn equity ": 0.3, "Gold": 0.3})
    report = holdings_check(example_prices(), messy, SETTINGS)
    assert list(report.weights.index) == ["BMO CN Equity", "GOLD"]


def test_a_ticker_with_no_prices_raises():
    with pytest.raises(ValueError, match="SU CN Equity"):
        holdings_check(example_prices(), pd.Series({"BMO CN Equity": 0.5, "SU CN Equity": 0.2}), SETTINGS)


def test_impossible_limits_give_a_note_not_a_crash():
    impossible = FundSettings(target_vol=0.05, capital=CAPITAL, min_bets=4, max_position=0.5,
                              max_gross=1.5, window=WINDOW)
    report = holdings_check(example_prices(), CURRENT, impossible)   # 4 bets from 3 assets
    assert report.optimized is None
    assert "optimized" not in report.summary.columns
    assert any("No optimized portfolio" in n for n in report.notes)


def test_success_criterion_reads_the_backtest_table():
    table = pd.DataFrame({
        "volatility": [0.048, 0.052, 0.050], "max_drawdown": [-0.04, -0.06, -0.05],
        "sharpe": [0.55, 0.60, 0.40], "turnover": [0.05, 0.12, 0.01], "realized_bets": [3, 2, 3],
    }, index=["constrained", "min_variance", "equal_weight"])
    assert [ok for _, ok in success_criterion(table)] == [True, True, True, True]
    table.loc["constrained", "sharpe"] = 0.4
    assert [ok for _, ok in success_criterion(table)][-1] is False


def test_format_report_is_one_readable_page(report):
    text = format_report(report)
    assert "HOLDINGS CHECK" in text and "Summary" in text and "Optimized positions" in text
    assert len(text.splitlines()) < 60


# The script

def load_script():
    path = Path(__file__).parents[1] / "scripts" / "check_holdings.py"
    spec = importlib.util.spec_from_file_location("check_holdings", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("backtest", [False, True], ids=["quick", "with-backtest"])
def test_script_runs_end_to_end(tmp_path, capsys, backtest):
    prices = example_prices(days=WINDOW + 21 * 5)
    prices_path = tmp_path / "prices.csv"
    prices.to_csv(prices_path, index_label="Dates")
    holdings = write(tmp_path, "port.csv", PORT_EXPORT)
    proposed = write(tmp_path, "after.csv", "Ticker,Weight\nBMO CN Equity,0.25\nTD CN Equity,0.15\nGOLD,0.15\nCNQ CN Equity,0.05\n")
    args = ["--prices", str(prices_path), "--holdings", str(holdings), "--proposed", str(proposed),
            "--capital", "1000000", "--target", "0.05", "--min-bets", "2", "--max-position", "0.5",
            "--max-gross", "1.5", "--window", str(WINDOW)]
    if backtest:
        args.append("--backtest")
    assert load_script().main(args) == 0
    out = capsys.readouterr().out
    assert "HOLDINGS CHECK" in out
    assert ("Success criterion" in out) == backtest
    assert (tmp_path / "port_report.txt").exists()
    assert (tmp_path / "port_weights.csv").exists()


def script_args(tmp_path):
    prices = example_prices(days=WINDOW + 21 * 5)
    prices_path = tmp_path / "prices.csv"
    prices.to_csv(prices_path, index_label="Dates")
    holdings = write(tmp_path, "port.csv", PORT_EXPORT)
    return ["--prices", str(prices_path), "--holdings", str(holdings), "--capital", "1000000",
            "--target", "0.05", "--min-bets", "2", "--max-position", "0.5", "--max-gross", "1.5",
            "--window", str(WINDOW), "--backtest"]


def test_exclude_leaves_a_stock_out_of_the_backtest_only(tmp_path, capsys):
    # Short ticker, any case: matched to "TD CN Equity"
    assert load_script().main(script_args(tmp_path) + ["--exclude", "td cn"]) == 0
    out = capsys.readouterr().out
    assert "Left out of the backtest only: TD CN Equity." in out
    # The holdings check itself still includes it
    weights = pd.read_csv(tmp_path / "port_weights.csv", index_col="ticker")
    assert "TD CN Equity" in weights.index


def test_exclude_names_a_ticker_that_isnt_held(tmp_path, capsys):
    with pytest.raises(SystemExit):
        load_script().main(script_args(tmp_path) + ["--exclude", "ZZZ CN"])
    assert "ZZZ CN" in capsys.readouterr().err


def test_benchmark_adds_index_rows_to_the_backtest(tmp_path, capsys):
    # CNQ is in the price file but not held, so it can stand in for an index
    assert load_script().main(script_args(tmp_path) + ["--benchmark", "cnq cn"]) == 0
    out = capsys.readouterr().out
    assert "CNQ CN (as is)" in out and "CNQ CN (at target)" in out
    assert "Index (as is): fully in the index" in out
    # It isn't added to the holdings check
    weights = pd.read_csv(tmp_path / "port_weights.csv", index_col="ticker")
    assert "CNQ CN Equity" not in weights.index


def test_benchmark_must_be_in_the_prices_and_not_held(tmp_path, capsys):
    with pytest.raises(SystemExit):
        load_script().main(script_args(tmp_path) + ["--benchmark", "SPY US"])
    assert "SPY US" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        load_script().main(script_args(tmp_path) + ["--benchmark", "BMO CN"])
    assert "one of the holdings" in capsys.readouterr().err


def test_exclude_needs_the_backtest(tmp_path, capsys):
    args = [a for a in script_args(tmp_path) if a != "--backtest"]
    with pytest.raises(SystemExit):
        load_script().main(args + ["--exclude", "TD CN"])
    assert "--backtest" in capsys.readouterr().err
