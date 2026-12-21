"""Tests for reading a Bloomberg PORT holdings export, on made-up files in PORT's layout.

The layout follows a real export: an info block, a two-row header ("% Wgt", "Mkt Val",
"Pos" over "Port" / "Bmrk" / "Diff"), a Total row, sector rows indented by 3 spaces,
and securities indented by 6, with short tickers, options and a currency line for cash.
"""

import importlib.util
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest

from portfolio_optimizer.data import synthetic_prices
from portfolio_optimizer.report import FundSettings, format_report, holdings_check, read_holdings

INFO = [["As Of Date", "Currency", "Universe Name", "Classification"],
        ["11/30/2026", "CAD", "Test L/S", "GICS Sector"],
        []]
HEADER = [[None, "#", None, "% Wgt", None, None, "Mkt Val", None, None, "Pos", None, "Price"],
          ["Classification", "Port", "Bmrk", "Port", "Bmrk", "Diff", "Port", "Bmrk", "Diff", "Port", "Bmrk", None]]
#            name,                          % Wgt, Mkt Val
BODY = [("Total",                           100.0, 1_000_000.0),
        ("   Financials",                    45.0,   450_000.0),
        ("      AAA CN",                     25.0,   250_000.0),
        ("      BBB US",                     20.0,   200_000.0),
        ("   Energy",                        15.0,   150_000.0),
        ("      CCC CN",                     20.0,   200_000.0),
        ("      DDD US",                     -5.0,   -50_000.0),
        ("   Not Classified",                40.0,   400_000.0),
        ("      CCC 12 C30",                  2.0,    20_000.0),
        ("      SPY 12 P500",                -1.0,   -10_000.0),
        ("      CAD",                        39.0,   390_000.0)]


def port_rows(body=BODY, header=HEADER):
    rows = [list(r) for r in INFO] + [list(r) for r in header]
    for name, wgt, val in body:
        rows.append([name, 1, None, wgt, None, None, val, None, None, 100, None, 10.0])
    width = max(len(r) for r in rows)
    return [r + [None] * (width - len(r)) for r in rows]


def write_xlsx(path, rows):
    wb = openpyxl.Workbook()
    for row in rows:
        wb.active.append(row)
    wb.save(path)
    return path


def write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, header=False, index=False)
    return path


@pytest.fixture(params=["xlsx", "csv"])
def export(request, tmp_path):
    path = tmp_path / f"port.{request.param}"
    return (write_xlsx if request.param == "xlsx" else write_csv)(path, port_rows())


def test_keeps_only_security_rows_with_full_tickers(export):
    h = read_holdings(export)
    assert list(h.weights.index) == ["AAA CN Equity", "BBB US Equity", "CCC CN Equity", "DDD US Equity"]


def test_weights_are_market_value_over_the_total(export):
    h = read_holdings(export)
    assert h.capital == pytest.approx(1_000_000)
    assert h.weights.to_dict() == pytest.approx(
        {"AAA CN Equity": 0.25, "BBB US Equity": 0.20, "CCC CN Equity": 0.20, "DDD US Equity": -0.05})


def test_options_are_set_aside_and_cash_is_skipped(export):
    h = read_holdings(export)
    assert h.set_aside.to_dict() == pytest.approx({"CCC 12 C30": 0.02, "SPY 12 P500": -0.01})
    assert "CAD" not in h.weights.index and "CAD Equity" not in h.weights.index


def test_reads_the_info_block(export):
    h = read_holdings(export)
    assert h.info["Currency"] == "CAD"
    assert h.info["Universe Name"] == "Test L/S"


def test_capital_given_overrides_the_total(export):
    h = read_holdings(export, capital=2_000_000)
    assert h.weights["AAA CN Equity"] == pytest.approx(0.125)


def test_weight_column_is_used_without_market_values(tmp_path):
    header = [[None, "#", None, "% Wgt"], ["Classification", "Port", "Bmrk", "Port"]]
    rows = [list(r) for r in INFO] + header + [[n, 1, None, w] for n, w, _ in BODY]
    h = read_holdings(write_xlsx(tmp_path / "w.xlsx", rows))
    assert h.capital is None
    assert h.weights["AAA CN Equity"] == pytest.approx(0.25)
    assert h.weights["DDD US Equity"] == pytest.approx(-0.05)


def test_flat_export_without_sectors(tmp_path):
    body = [("Total", 100.0, 1_000_000.0), ("   AAA CN", 60.0, 600_000.0), ("   CAD", 40.0, 400_000.0)]
    h = read_holdings(write_xlsx(tmp_path / "flat.xlsx", port_rows(body)))
    assert h.weights.to_dict() == pytest.approx({"AAA CN Equity": 0.6})


def test_tickers_with_a_yellow_key_are_kept():
    body = [("Total", 100.0, 100.0), ("   AAA CN Equity", 50.0, 50.0), ("   USDCAD Curncy", 50.0, 50.0)]
    from portfolio_optimizer.report import _read_port
    h = _read_port(pd.DataFrame(port_rows(body)), "test", None)
    assert list(h.weights.index) == ["AAA CN Equity"]


def test_simple_csv_still_works(tmp_path):
    path = tmp_path / "simple.csv"
    path.write_text("Ticker,Weight\nBMO CN Equity,0.25\nGOLD,0.15\n")
    h = read_holdings(path)
    assert h.weights.to_dict() == pytest.approx({"BMO CN Equity": 0.25, "GOLD": 0.15})
    assert h.set_aside.empty


# Through the check and the script

def prices_for(tickers, days=60 + 21 * 3):
    n = len(tickers)
    cov = pd.DataFrame(0.04 * (0.3 * np.ones((n, n)) + 0.7 * np.eye(n)), index=tickers, columns=tickers)
    return synthetic_prices(cov, days=days, seed=1, start="2024-01-01")


def test_set_aside_positions_appear_in_the_report(tmp_path):
    h = read_holdings(write_xlsx(tmp_path / "port.xlsx", port_rows()))
    settings = FundSettings(target_vol=0.05, capital=h.capital, min_bets=2, max_position=0.5,
                            max_gross=1.5, window=60)
    report = holdings_check(prices_for(list(h.weights.index)), h.weights, settings, set_aside=h.set_aside)
    text = format_report(report)
    assert "Left out of the risk measures" in text and "CCC 12 C30" in text
    assert any("left out of the risk measures" in n for n in report.notes)


def test_script_reads_a_port_export_and_takes_capital_from_it(tmp_path, capsys):
    holdings = write_xlsx(tmp_path / "port.xlsx", port_rows())
    tickers = ["AAA CN Equity", "BBB US Equity", "CCC CN Equity", "DDD US Equity"]
    prices_path = tmp_path / "prices.csv"
    prices_for(tickers).to_csv(prices_path, index_label="Dates")
    spec = importlib.util.spec_from_file_location(
        "check_holdings", Path(__file__).parents[1] / "scripts" / "check_holdings.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.main(["--prices", str(prices_path), "--holdings", str(holdings), "--target", "0.05",
                        "--min-bets", "2", "--max-position", "0.5", "--max-gross", "1.5", "--window", "60"]) == 0
    out = capsys.readouterr().out
    assert "Capital $1,000,000" in out
    assert "Left out of the risk measures" in out
