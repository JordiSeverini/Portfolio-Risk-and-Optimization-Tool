"""Holdings check and report (M7): the part a fund actually runs.

Answers: how risky and how diversified is what we hold right now, and what would
this trade change? It joins every earlier milestone into one step:

1. Load the holdings (a Bloomberg PORT export, or a simple ticker/weight CSV) as
   weights of the fund's capital, cash included.
2. Estimate the covariance for those tickers from the price export (M5, M2).
3. Measure the current holdings, and a proposed trade if given (M1).
4. Build the optimized portfolio for the same tickers (M3) and scale it to the
   fund's volatility target (M4).
5. Compare them side by side, optionally with the backtest summary (M6).

Weights are shares of the fund's whole capital. Whatever they don't add up to is cash.
"""

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from portfolio_optimizer.covariance import estimate_covariance
from portfolio_optimizer.diversification import (
    effective_number_of_bets,
    largest_pattern_share,
    minimum_torsion_bets,
)
from portfolio_optimizer.optimizers import InfeasibleLimits, constrained_min_variance
from portfolio_optimizer.scaling import scale_to_target

# Column names recognised in a holdings export, checked in this order (case-insensitive)
TICKER_COLUMNS = ("ticker", "security", "security id", "name", "id")
VALUE_COLUMNS = ("market value", "mkt value", "mkt val", "market val", "value")
WEIGHT_COLUMNS = ("weight", "% weight", "% wgt", "wgt", "% of portfolio")

# How far the constrained portfolio's Sharpe ratio may trail unconstrained minimum
# variance and still count as "similar" in the success criterion
SIMILAR_SHARPE = 0.1


@dataclass
class FundSettings:
    """One fund's settings.

    target_vol: volatility target for the whole portfolio, cash included, annualized.
    capital: the fund's capital in dollars, cash included.
    min_bets, max_position, max_gross: the optimizer's limits (see constrained_min_variance).
    window: days of returns for the covariance estimate (504 = about two years).
    bets_measure: how bets are counted, "torsion" (default) or "pca".
    """

    target_vol: float
    capital: float
    min_bets: float
    max_position: float
    max_gross: float
    window: int = 504
    bets_measure: str = "torsion"


@dataclass
class HoldingsReport:
    """What the holdings check produces.

    summary: one row per measure, one column per portfolio (current, proposed, optimized).
    weights: one row per ticker: each portfolio's weights, the changes from current,
        and the same in dollars.
    optimized: the scaled optimized portfolio from M4, or None if it couldn't be built.
    notes: anything the reader should know.
    settings: the fund's settings used.
    """

    summary: pd.DataFrame
    weights: pd.DataFrame
    optimized: object
    notes: list = field(default_factory=list)
    settings: FundSettings = None
    set_aside: pd.Series = None


@dataclass
class Holdings:
    """A fund's holdings, read from a file.

    weights: positions the risk measures use, as shares of capital (cash excluded:
        it's whatever these don't add up to, less anything set aside).
    capital: the fund's total capital, cash included, if the file gives it.
    set_aside: positions left out of the risk measures, e.g. options, as shares of capital.
    info: what the export says about itself, e.g. its date, currency and portfolio name.
    """

    weights: pd.Series
    capital: float = None
    set_aside: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    info: dict = field(default_factory=dict)


# ---------- Loading holdings ----------

# Bloomberg's "yellow keys": the last word of a full ticker, e.g. "BMO CN Equity"
YELLOW_KEYS = ("EQUITY", "INDEX", "COMDTY", "CURNCY", "CORP", "GOVT", "MTGE", "MUNI", "PFD", "M-MKT")
# Options as PORT shows them, e.g. "XYZ 12 C30" (December call, strike 30) or the
# full form "XYZ US 12/18/26 C30 Equity"
OPTION_SHORT = re.compile(r"^\S+ \d{1,2} [CP]\d+(\.\d+)?$")
OPTION_FULL = re.compile(r"\d{1,2}/\d{1,2}/\d{2,4} [CP]\d+(\.\d+)?")
# Labels PORT puts in its header rows
PORT_FIELDS = ("% Wgt", "Mkt Val", "Pos")
PORT_INFO = ("As Of Date", "Currency", "Universe Name", "Portfolio", "Benchmark", "Classification")


def read_holdings(path, capital=None):
    """Holdings from a Bloomberg PORT export (.xlsx or .csv) or a simple CSV.

    A PORT export is recognised by its header ("% Wgt", "Mkt Val", "Pos" with "Port"
    underneath). From it:
    - only the security rows are kept: the most indented level, below the Total and
      the sector rows
    - currency rows (e.g. "CAD") are cash
    - options (e.g. "XYZ 12 C30") are set aside: their value doesn't move in a straight
      line with a price, so they don't belong in the covariance-based measures
    - short tickers such as "BMO CN" get Bloomberg's "Equity" key, to match the prices
    - weight = market value / capital, with capital taken from the Total row unless given;
      without a market value column, "% Wgt" is used
    Anything else is read by load_holdings (a ticker/weight or market value CSV).
    """
    raw = _read_grid(path)
    if _port_header_row(raw) is not None:
        return _read_port(raw, path, capital)
    return Holdings(weights=load_holdings(path, capital), capital=capital)


def _read_grid(path):
    """Every cell of the file as it appears, no header assumed."""
    if str(path).lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path, header=None, dtype=object)
    return pd.read_csv(path, header=None, dtype=str, keep_default_na=False)


def _cell(value):
    return "" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)


def _port_header_row(raw):
    """Row number of PORT's field names ("% Wgt", "Mkt Val"...), or None if this isn't a PORT export."""
    for r in range(min(len(raw) - 1, 15)):
        names = {_cell(v).strip() for v in raw.iloc[r]}
        below = {_cell(v).strip() for v in raw.iloc[r + 1]}
        if names & set(PORT_FIELDS) and "Port" in below:
            return r
    return None


def _read_port(raw, path, capital):
    top = _port_header_row(raw)
    names, below = raw.iloc[top], raw.iloc[top + 1]

    def column(label):
        """The "Port" column under a field name (PORT also shows benchmark and difference columns)."""
        for j, v in names.items():
            if _cell(v).strip() == label:
                return j if _cell(below[j]).strip() in ("Port", "") else j
        return None

    value_col, weight_col = column("Mkt Val"), column("% Wgt")
    if value_col is None and weight_col is None:
        raise ValueError(f"{path} has neither a 'Mkt Val' nor a '% Wgt' column")

    # What the export says about itself: labels in one row, values in the next
    info = {}
    for r in range(top):
        for j, v in raw.iloc[r].items():
            label = _cell(v).strip()
            if label in PORT_INFO and r + 1 < top:
                info[label] = _cell(raw.iloc[r + 1][j]).strip()

    body = raw.iloc[top + 2:]
    rows = []
    for _, row in body.iterrows():
        name = _cell(row.iloc[0])
        if not name.strip():
            continue
        indent = len(name) - len(name.lstrip(" "))
        value = _number(_cell(row[value_col])) if value_col is not None else None
        weight = _number(_cell(row[weight_col])) if weight_col is not None else None
        rows.append((indent, _tidy(name), value, weight))

    total = next((r for r in rows if r[1].upper() == "TOTAL"), None)
    if capital is None and total is not None and value_col is not None:
        capital = total[2]
    holdings = [r for r in rows if r[1].upper() != "TOTAL"]
    deepest = max(r[0] for r in holdings)
    holdings = [r for r in holdings if r[0] == deepest]

    weights, set_aside = {}, {}
    for _, name, value, weight in holdings:
        if value_col is not None and capital:
            share = value / capital
        elif weight_col is not None:
            share = weight / 100
        else:
            raise ValueError(f"{path} has market values but no total; pass the fund's capital")
        if _is_cash(name):
            continue
        if _is_option(name):
            set_aside[name] = set_aside.get(name, 0.0) + share
            continue
        ticker = _full_ticker(name)
        weights[ticker] = weights.get(ticker, 0.0) + share

    if not weights:
        raise ValueError(f"{path} has no holdings")
    return Holdings(
        weights=pd.Series(weights, name="weight").rename_axis("ticker"),
        capital=capital,
        set_aside=pd.Series(set_aside, dtype=float, name="weight").rename_axis("position"),
        info=info,
    )


def _full_ticker(ticker):
    """'BMO CN' -> 'BMO CN Equity'; tickers that already end in a yellow key are kept."""
    return ticker if ticker.split()[-1].upper() in YELLOW_KEYS else f"{ticker} Equity"


def _is_cash(name):
    key = _key(name)
    return (bool(re.fullmatch(r"[A-Z]{3}", key)) or "CASH" in key or key.endswith(" CURNCY")
            or key.endswith(" DOLLAR") or key.endswith(" DOLLARS"))


def _is_option(name):
    return bool(OPTION_SHORT.match(_tidy(name)) or OPTION_FULL.search(_tidy(name)))


def load_holdings(path, capital=None):
    """Holdings as weights of the fund's capital, from a PORT export or a simple CSV.

    - A market value column (e.g. PORT's "Market Value") is used when there is one:
      weight = market value / capital. This is the PORT route, because PORT's own
      weights usually leave cash out.
    - Otherwise a weight column is used as a share of capital (decimals, e.g. 0.25).
      Values shown as percentages (any above 1.5, or a column named with "%") are
      divided by 100.
    - Cash lines (a ticker containing "cash", or a currency such as "CAD Curncy") and
      total lines are skipped: cash is whatever the holdings don't add up to.
    - Numbers may have thousands separators, $ signs, or brackets for negatives.
    - A ticker listed twice is added up.

    Returns a pandas Series of ticker to weight. capital is needed when the file has
    market values; a weight-only file doesn't need it. For a full PORT export, use
    read_holdings, which also handles its header, sector rows and options.
    """
    if str(path).lower().endswith((".xlsx", ".xls")):
        raise ValueError(f"{path} isn't a recognised PORT export; save simple holdings as CSV")
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    columns = {c.strip().lower(): c for c in raw.columns}

    ticker_col = _find(columns, TICKER_COLUMNS) or raw.columns[0]
    value_col = _find(columns, VALUE_COLUMNS)
    weight_col = _find(columns, WEIGHT_COLUMNS)
    if value_col is None and weight_col is None:
        raise ValueError(f"{path} has no market value or weight column. Columns found: {list(raw.columns)}")

    tickers = raw[ticker_col].map(_tidy)
    keep = (tickers != "") & ~tickers.map(_is_cash_or_total)

    if value_col is not None:
        if not capital:
            raise ValueError(f"{path} gives market values: pass the fund's capital to turn them into weights")
        weights = raw.loc[keep, value_col].map(_number) / capital
    else:
        weights = raw.loc[keep, weight_col].map(_number)
        if "%" in weight_col or weights.abs().max() > 1.5:
            weights = weights / 100

    result = weights.groupby(tickers[keep].to_numpy(), sort=False).sum()
    result.index.name = "ticker"
    if result.abs().sum() == 0:
        raise ValueError(f"{path} has no holdings")
    if value_col is not None and result.sum() > 1 + 1e-6:
        raise ValueError(f"holdings in {path} add up to {result.sum():.1%} of capital; check the capital figure")
    return result.rename("weight")


def _find(columns, candidates):
    for name in candidates:
        if name in columns:
            return columns[name]
    return None


def _tidy(text):
    """Ticker with spaces trimmed and runs of spaces collapsed."""
    return re.sub(r"\s+", " ", str(text)).strip()


def _key(ticker):
    """Matching key: case and spacing ignored, so 'bmo cn equity' matches 'BMO CN Equity'."""
    return _tidy(ticker).upper()


def _is_cash_or_total(ticker):
    key = _key(ticker)
    return "CASH" in key or key.endswith(" CURNCY") or key.startswith("TOTAL")


def _number(text):
    """'250,000' -> 250000.0; '(1,200)' -> -1200.0; '$5.5' -> 5.5; '' -> 0.0."""
    text = str(text).strip().replace(",", "").replace("$", "").replace("%", "")
    if text == "":
        return 0.0
    negative = text.startswith("(") and text.endswith(")")
    value = float(text.strip("()"))
    return -value if negative else value


# ---------- The check ----------

def holdings_check(prices, current, settings, proposed=None, set_aside=None):
    """Measure the current holdings, a proposed trade and the optimized portfolio.

    set_aside: optional positions left out of the risk measures (e.g. options from
    read_holdings), listed in the report so nothing is hidden.
    prices: the price table from M5. current, proposed: Series of ticker to weight
    (share of capital), e.g. from load_holdings. settings: a FundSettings.
    Returns a HoldingsReport. If the optimizer can't meet the limits, the report
    still comes back, with the optimized column empty and a note saying why.
    """
    current = pd.Series(current, dtype=float)
    holdings = {"current": current}
    if proposed is not None:
        holdings["proposed"] = pd.Series(proposed, dtype=float)

    # Every ticker held now or after the trade, matched to the price file's names
    tickers = list(dict.fromkeys(t for w in holdings.values() for t in w.index))
    names = _match_prices(tickers, prices.columns)
    holdings = {k: w.rename(index=names) for k, w in holdings.items()}
    tickers = [names[t] for t in tickers]

    cov = estimate_covariance(prices[tickers], window=settings.window)
    notes = []

    # Optimized portfolio for the same tickers, scaled to the fund's target
    optimized = None
    try:
        mix = constrained_min_variance(
            cov.to_numpy(), min_bets=settings.min_bets, max_position=settings.max_position,
            max_gross=settings.max_gross, bets_measure=settings.bets_measure,
        )
        optimized = scale_to_target(pd.Series(mix, index=tickers), cov,
                                    target_vol=settings.target_vol, capital=settings.capital)
        holdings["optimized"] = optimized.positions / settings.capital
        if optimized.capped:
            notes.append(f"The optimized portfolio couldn't reach the {settings.target_vol:.1%} target: "
                         f"limited by {optimized.limited_by}.")
    except InfeasibleLimits as err:
        notes.append(f"No optimized portfolio: {err}")

    weights = pd.DataFrame({k: w.reindex(tickers, fill_value=0.0) for k, w in holdings.items()})
    summary = pd.DataFrame({k: _measure(cov, weights[k], settings) for k in weights.columns})

    # Changes from current, as weights and in dollars
    for k in weights.columns.drop("current"):
        weights[f"{k} change"] = weights[k] - weights["current"]
    for k in list(weights.columns):
        weights[f"{k} $"] = weights[k] * settings.capital

    if set_aside is not None and len(set_aside):
        notes.append(f"{len(set_aside)} position(s) worth {set_aside.sum():.1%} of capital are left out of the "
                     "risk measures (options don't move in a straight line with a price). They're listed above.")
    return HoldingsReport(summary=summary, weights=weights, optimized=optimized, notes=notes,
                          settings=settings, set_aside=set_aside)


def _match_prices(tickers, price_columns):
    """Map each holding's ticker to the price file's exact column name, or name the missing ones."""
    by_key = {_key(c): c for c in price_columns}
    missing = [t for t in tickers if _key(t) not in by_key]
    if missing:
        raise ValueError(f"no prices for: {', '.join(missing)}. Add them to the price export.")
    return {t: by_key[_key(t)] for t in tickers}


def _measure(cov, weights, settings):
    """The report's measures for one portfolio, weights as shares of capital."""
    w = weights.to_numpy()
    c = cov.to_numpy()
    held = np.abs(w).sum() > 0
    count = minimum_torsion_bets if settings.bets_measure == "torsion" else effective_number_of_bets
    return {
        "volatility": float(np.sqrt(w @ c @ w)),
        "bets": count(c, w) if held else np.nan,
        "largest_pattern_share": largest_pattern_share(c, w) if held else np.nan,
        "invested": float(w.sum()),
        "cash": float(1 - w.sum()),
        "cash $": float((1 - w.sum()) * settings.capital),
        "gross": float(np.abs(w).sum()),
    }


# ---------- Success criterion and the text report ----------

def success_criterion(backtest_summary):
    """Check the backtest against the criterion fixed before the first run.

    Our constrained portfolio should show lower volatility, a shallower drawdown and
    lower turnover than unconstrained minimum variance, at a similar or better Sharpe
    ratio (no more than 0.1 below). Returns a list of (test, passed) pairs.
    """
    ours, theirs = backtest_summary.loc["constrained"], backtest_summary.loc["min_variance"]
    return [
        ("lower volatility than unconstrained minimum variance", bool(ours["volatility"] < theirs["volatility"])),
        ("shallower drawdown", bool(ours["max_drawdown"] > theirs["max_drawdown"])),
        ("lower turnover", bool(ours["turnover"] < theirs["turnover"])),
        ("similar or better Sharpe ratio", bool(ours["sharpe"] >= theirs["sharpe"] - SIMILAR_SHARPE)),
    ]


def format_report(report, backtest_summary=None):
    """The report as plain text that fits on one page."""
    s = report.settings
    lines = [
        "HOLDINGS CHECK",
        f"Capital ${s.capital:,.0f} | target volatility {s.target_vol:.1%} | "
        f"limits: {s.min_bets:g}+ bets, positions within ±{s.max_position:.0%}, gross up to {s.max_gross:g}x",
        "",
        "Summary",
    ]
    t = report.summary
    show = pd.DataFrame({
        "Volatility": t.loc["volatility"].map(lambda v: f"{v:.2%}"),
        "Bets": t.loc["bets"].map(lambda v: "-" if pd.isna(v) else f"{v:.2f}"),
        "Largest move": t.loc["largest_pattern_share"].map(lambda v: "-" if pd.isna(v) else f"{v:.0%}"),
        "Invested": t.loc["invested"].map(lambda v: f"{v:.1%}"),
        "Cash": t.loc["cash $"].map(lambda v: f"${v:,.0f}"),
        "Gross": t.loc["gross"].map(lambda v: f"{v:.2f}x"),
    }).T
    lines += [show.to_string(), "", "Weights (share of capital)"]

    w = report.weights
    cols = [c for c in w.columns if not c.endswith("$")]
    lines += [w[cols].map(lambda v: f"{v:+.1%}" if v else "0").to_string()]

    if report.optimized is not None:
        lines += ["", "Optimized positions ($)",
                  report.optimized.positions.map(lambda v: f"{v:,.0f}").to_string(),
                  f"Cash: ${report.optimized.cash:,.0f}"]

    if backtest_summary is not None:
        b = backtest_summary
        table = pd.DataFrame({
            "Volatility": b["volatility"].map(lambda v: f"{v:.2%}"),
            "Max drawdown": b["max_drawdown"].map(lambda v: f"{v:.1%}"),
            "Sharpe": b["sharpe"].map(lambda v: "-" if pd.isna(v) else f"{v:.2f}"),
            "Turnover": b["turnover"].map(lambda v: "-" if pd.isna(v) else f"{v:.1%}"),
            "Bets": b["realized_bets"].map(lambda v: "-" if pd.isna(v) else f"{v:.2f}"),
        })
        lines += ["", "Backtest (monthly rebalancing, each portfolio at the same target)", table.to_string()]
        if any(str(name).endswith("(as is)") for name in b.index):
            lines += ["  Index (as is): fully in the index throughout. Index (at target): scaled monthly "
                      "to the same target as the portfolios."]
        lines += ["", "Success criterion vs unconstrained minimum variance"]
        lines += [f"  [{'pass' if ok else 'fail'}] {test}" for test, ok in success_criterion(b)]

    if report.set_aside is not None and len(report.set_aside):
        lines += ["", "Left out of the risk measures (share of capital)",
                  report.set_aside.map(lambda v: f"{v:+.2%}").to_string()]

    if report.notes:
        lines += ["", "Notes"] + [f"  - {n}" for n in report.notes]
    return "\n".join(lines)
