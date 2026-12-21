"""Scaling: size each portfolio to its volatility target.

The optimizer (M3) decides the mix: weights that add up to 1. This step decides how
much of the portfolio's capital goes into that mix. The rest stays in cash.

The target applies to the whole portfolio, cash included. Cash has no volatility and
doesn't move with anything, so investing a share k of capital in a mix with volatility
v gives the whole portfolio a volatility of k * v. To hit the target:

    share of capital to invest = target volatility / mix volatility

Scaling multiplies return and volatility by the same factor, so return per unit of
risk is unchanged. Each portfolio is scaled separately, with its own capital and target.

No borrowing: the share invested never goes above 100% of capital. If the target is
above the mix's own volatility, the whole portfolio is invested and the result reports
the lower volatility it actually reaches.

Units: the target and the covariance must be in the same units, for example both
annualized (estimate_covariance in M2 returns an annualized covariance).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ScaledPortfolio:
    """A portfolio sized to its volatility target.

    share_invested: share of capital put into the mix (0.2 = 20%), never above 1.
    positions: dollar amount in each asset (negative = short), labelled by asset.
    cash: capital left uninvested, never below 0.
    volatility: the whole portfolio's volatility, cash included.
    capped: True if a limit stopped it short of the target.
    limited_by: which limit did: "capital" (no borrowing) or "exposure cap"; None if
        the target was reached.
    """

    share_invested: float
    positions: pd.Series
    cash: float
    volatility: float
    capped: bool
    limited_by: str | None


def scale_to_target(weights, cov, *, target_vol, capital, max_exposure=None):
    """Size an optimized mix so the whole portfolio, cash included, hits target_vol.

    - weights: the mix from the optimizer, adding up to 1 (negative = short).
      A pandas Series keeps its asset labels; otherwise the covariance's columns are used.
    - cov: covariance matrix of the same assets, in the same units as target_vol.
    - target_vol: the portfolio's volatility target, e.g. 0.02 for 2% a year.
    - capital: the portfolio's capital, e.g. 10_000_000.
    - max_exposure: optional exposure cap on the whole portfolio, as a multiple of
      capital (longs plus shorts). Off by default: portfolios hold plenty of
      uninvested capital, so it rarely matters. If it would bind, the portfolio invests
      only up to the cap and reports the lower volatility it actually reached.

    Never borrows: if the target needs more than 100% of capital, it invests 100%,
    sets capped and limited_by="capital", and reports the volatility reached.
    """
    labels = _labels(weights, cov)
    # Both labelled: line the covariance up with the weights by name, not by position
    if isinstance(weights, pd.Series) and isinstance(cov, pd.DataFrame):
        cov = cov.loc[weights.index, weights.index]
    weights = np.asarray(weights, dtype=float)
    cov = np.asarray(cov, dtype=float)

    if target_vol <= 0:
        raise ValueError(f"target_vol must be above 0, got {target_vol}")
    if capital <= 0:
        raise ValueError(f"capital must be above 0, got {capital}")
    if abs(weights.sum() - 1) > 1e-6:
        raise ValueError(f"weights must add up to 1, they add up to {weights.sum():.6f}")
    if max_exposure is not None and max_exposure <= 0:
        raise ValueError(f"max_exposure must be above 0, got {max_exposure}")

    mix_vol = float(np.sqrt(weights @ cov @ weights))
    if mix_vol <= 0:
        raise ValueError("the mix has no volatility, so it can't be scaled to a target")

    # The share of capital that brings the whole portfolio to the target
    share = target_vol / mix_vol
    limited_by = None

    # No borrowing: at most all of the capital goes into the mix
    if share > 1:
        share, limited_by = 1.0, "capital"

    # Exposure cap: longs plus shorts of the whole portfolio, share * sum(|w|)
    if max_exposure is not None:
        gross = share * np.abs(weights).sum()
        if gross > max_exposure:
            share, limited_by = max_exposure / np.abs(weights).sum(), "exposure cap"

    positions = pd.Series(share * weights * capital, index=labels)
    return ScaledPortfolio(
        share_invested=float(share),
        positions=positions,
        cash=float(capital * (1 - share)),
        volatility=float(share * mix_vol),
        capped=limited_by is not None,
        limited_by=limited_by,
    )


def _labels(weights, cov):
    """Asset names for the positions: from the weights if labelled, else from the covariance."""
    if isinstance(weights, pd.Series):
        return weights.index
    if isinstance(cov, pd.DataFrame):
        return cov.columns
    return pd.RangeIndex(len(weights))
