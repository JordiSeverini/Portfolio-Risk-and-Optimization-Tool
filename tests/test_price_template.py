"""Tests for the Bloomberg price template (the Excel sheet of BDH formulas)."""

import importlib.util
from pathlib import Path

import openpyxl
import pytest

from portfolio_optimizer.data import price_template
from test_port_export import port_rows, write_xlsx

TICKERS = ["BMO CN Equity", "MSFT US Equity", "7203 JP Equity"]


def open_sheet(path):
    return openpyxl.load_workbook(path)["Prices"]


def test_header_row_has_dates_then_the_tickers(tmp_path):
    sheet = open_sheet(price_template(TICKERS, tmp_path / "t.xlsx", "20210101", "20251128"))
    assert [c.value for c in sheet[1]] == ["Dates"] + TICKERS


def test_first_formula_fills_dates_and_the_first_ticker(tmp_path):
    sheet = open_sheet(price_template(TICKERS, tmp_path / "t.xlsx", "20210101", "20251128"))
    formula = sheet["A2"].value
    assert formula.startswith('=BDH(B$1,"PX_LAST","20210101","20251128"')
    assert '"Days=W"' in formula and '"Fill=B"' in formula and '"CapChg=Y"' in formula
    assert "Dates=H" not in formula
    assert sheet["B2"].value is None   # BDH fills B itself, next to the dates


def test_other_formulas_fill_prices_only(tmp_path):
    sheet = open_sheet(price_template(TICKERS, tmp_path / "t.xlsx", "20210101", "20251128"))
    for column in ("C", "D"):
        formula = sheet[f"{column}2"].value
        assert formula.startswith(f'=BDH({column}$1,')
        assert formula.endswith('"Dates=H")')


def test_prices_are_converted_to_one_currency(tmp_path):
    sheet = open_sheet(price_template(TICKERS, tmp_path / "t.xlsx", "20210101", "20251128"))
    assert '"Currency=CAD"' in sheet["A2"].value
    sheet = open_sheet(price_template(TICKERS, tmp_path / "u.xlsx", "20210101", "20251128", currency=None))
    assert "Currency" not in sheet["A2"].value


def test_dates_accept_other_formats_and_column_a_is_iso(tmp_path):
    sheet = open_sheet(price_template(TICKERS, tmp_path / "t.xlsx", "2024-06-01", "2025-11-28"))
    assert '"20240601","20251128"' in sheet["A2"].value
    # The whole column is formatted, not a block of cells, so Excel adds no empty rows to the CSV
    assert sheet.column_dimensions["A"].number_format == "yyyy-mm-dd"
    assert sheet.max_row == 2


def test_duplicates_are_dropped_and_how_to_sheet_is_included(tmp_path):
    path = price_template(TICKERS + ["BMO CN Equity"], tmp_path / "t.xlsx", "20210101", "20251128")
    wb = openpyxl.load_workbook(path)
    assert [c.value for c in wb["Prices"][1]] == ["Dates"] + TICKERS
    assert "Paste Special" in " ".join(str(c.value) for c in wb["How to"]["A"])


def test_no_tickers_raises(tmp_path):
    with pytest.raises(ValueError):
        price_template([], tmp_path / "t.xlsx", "20210101", "20251128")


def test_script_builds_the_template_from_a_port_export(tmp_path, capsys):
    holdings = write_xlsx(tmp_path / "port.xlsx", port_rows())
    out = tmp_path / "template.xlsx"
    spec = importlib.util.spec_from_file_location(
        "make_price_template", Path(__file__).parents[1] / "scripts" / "make_price_template.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.main(["--holdings", str(holdings), "--add", "ABX CN", "--start", "20220101",
                        "--end", "20251128", "--out", str(out)]) == 0
    header = [c.value for c in open_sheet(out)[1]]
    # Stocks from the export (options and cash skipped), plus the added ticker with its Equity key
    assert header == ["Dates", "AAA CN Equity", "BBB US Equity", "CCC CN Equity", "DDD US Equity", "ABX CN Equity"]
    assert "5 tickers" in capsys.readouterr().out
