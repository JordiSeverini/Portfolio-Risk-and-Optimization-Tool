"""Known-answer tests for the diversification measurement (docs: decision-4 memo, section 0).

Every test runs on both versions of the measurement. Known failures are marked
xfail(strict=True): the suite records them without going red, and pytest complains
if one of them unexpectedly starts passing.
"""

import numpy as np
import pytest

from portfolio_optimizer.diversification import (
    effective_number_of_bets,
    largest_pattern_share,
    minimum_torsion_bets,
)

N = 10
VOL = 0.20


def fails(reason):
    return pytest.mark.xfail(strict=True, reason=reason)


def both(pca_fails=None, torsion_fails=None):
    """Parametrize a test over both measures, marking the known failures."""
    return pytest.mark.parametrize("bets", [
        pytest.param(effective_number_of_bets, id="pca", marks=fails(pca_fails) if pca_fails else ()),
        pytest.param(minimum_torsion_bets, id="torsion", marks=fails(torsion_fails) if torsion_fails else ()),
    ])


def equicorrelated(rho, vols):
    """Covariance matrix where every pair of assets has correlation rho."""
    vols = np.asarray(vols, dtype=float)
    corr = np.full((len(vols), len(vols)), rho) + (1 - rho) * np.eye(len(vols))
    return np.outer(vols, vols) * corr


def generic_case(seed=42):
    """A realistic covariance matrix with unequal risks, and uneven long-only weights."""
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(N, 3 * N))
    cov = factors @ factors.T / (3 * N) * VOL**2
    weights = rng.uniform(0.02, 0.2, N)
    return cov, weights / weights.sum()


def risk_parity_weights(cov, iterations=500):
    """Weights where every asset contributes the same share of portfolio risk."""
    weights = 1 / np.sqrt(np.diag(cov))
    for _ in range(iterations):
        contributions = weights * (cov @ weights)
        weights *= np.sqrt(contributions.mean() / contributions)
    return weights / weights.sum()


@both()
def test_independent_assets_equal_weight_gives_n(bets):
    cov = VOL**2 * np.eye(N)
    weights = np.full(N, 1 / N)
    assert bets(cov, weights) == pytest.approx(N)


@both(torsion_fails="minimum torsion spreads the shared risk evenly across the assets, so it reads N")
def test_nearly_perfectly_correlated_assets_give_one(bets):
    # 0.999 rather than exactly 1: a perfectly correlated matrix can't be inverted
    cov = equicorrelated(0.999, np.full(N, VOL))
    weights = np.full(N, 1 / N)
    assert bets(cov, weights) == pytest.approx(1, abs=0.01)


@both(pca_fails="equal eigenvalues make the principal components arbitrary, so noise moves the answer")
def test_noisy_independent_assets_still_give_n(bets):
    # Noise of one part in a billion, far below any real estimation error
    noise = np.random.default_rng(0).normal(scale=1e-9, size=(N, N))
    cov = VOL**2 * np.eye(N) + (noise + noise.T) / 2
    weights = np.full(N, 1 / N)
    assert bets(cov, weights) == pytest.approx(N, rel=1e-3)


@both()
def test_scaling_weights_does_not_change_it(bets):
    cov, weights = generic_case()
    assert bets(cov, 3 * weights) == pytest.approx(bets(cov, weights))


@both()
def test_reordering_assets_does_not_change_it(bets):
    cov, weights = generic_case()
    order = np.random.default_rng(1).permutation(N)
    assert bets(cov[np.ix_(order, order)], weights[order]) == pytest.approx(bets(cov, weights))


@both(pca_fails="splitting a holding across two copies of the same asset raises the count")
def test_duplicate_asset_does_not_increase_it(bets):
    cov, weights = generic_case()
    # Asset 0 listed twice, with its weight split across the two copies: the same portfolio.
    # A tiny diagonal term keeps the matrix invertible, like a dual-listed share.
    index = np.r_[0, np.arange(N)]
    cov_dup = cov[np.ix_(index, index)] + 1e-10 * np.eye(N + 1)
    weights_dup = np.r_[weights[0] / 2, weights[0] / 2, weights[1:]]
    # Allow 0.1%: minimum torsion moves by about 0.002% here, PCA by about 15%
    assert bets(cov_dup, weights_dup) <= bets(cov, weights) * 1.001


@both(torsion_fails="minimum torsion reads 10: it agrees with risk parity's own measure of balance")
def test_risk_parity_on_highly_correlated_assets_is_about_one_bet(bets):
    # The pitch example: ten assets, all correlations 0.90, volatilities 15% to 40%
    cov = equicorrelated(0.90, np.linspace(0.15, 0.40, N))
    weights = risk_parity_weights(cov)
    contributions = weights * (cov @ weights)
    assert contributions / contributions.sum() == pytest.approx(np.full(N, 1 / N))
    assert bets(cov, weights) == pytest.approx(1, abs=0.1)


# Largest-pattern share

def market_plus_one_wild_stock():
    """Ten stocks at 20%, 0.6 correlated, plus one independent stock at 150% volatility."""
    vols = np.append(np.full(10, 0.20), 1.50)
    corr = np.full((11, 11), 0.6)
    corr[10, :] = corr[:, 10] = 0.0
    np.fill_diagonal(corr, 1.0)
    return np.outer(vols, vols) * corr


def test_one_volatile_stock_does_not_pass_for_the_market():
    # The largest covariance pattern is the wild stock alone; the market move is the ten
    cov = market_plus_one_wild_stock()
    weights = np.append(np.full(10, 0.09), 0.01)
    # A long portfolio of the ten follows the market: most of its risk is that move
    assert largest_pattern_share(cov, weights) > 0.8
    # Holding only the wild stock: none of its risk is the market move
    assert largest_pattern_share(cov, np.eye(11)[10]) == pytest.approx(0, abs=1e-12)


def test_hedged_long_short_barely_follows_the_market():
    cov = equicorrelated(0.90, np.full(N, VOL))
    weights = np.zeros(N)
    weights[0], weights[1] = 1.0, -1.0
    assert largest_pattern_share(cov, weights) == pytest.approx(0, abs=1e-12)


def test_share_is_between_0_and_1():
    cov, weights = generic_case()
    assert 0 <= largest_pattern_share(cov, weights) <= 1


def test_highly_correlated_equal_weight_is_all_one_pattern():
    cov = equicorrelated(0.90, np.full(N, VOL))
    assert largest_pattern_share(cov, np.full(N, 1 / N)) == pytest.approx(1)


def test_share_is_stable_under_noise_when_one_pattern_dominates():
    cov = equicorrelated(0.90, np.full(N, VOL))
    noise = np.random.default_rng(0).normal(scale=1e-9, size=(N, N))
    weights = np.full(N, 1 / N)
    assert largest_pattern_share(cov + (noise + noise.T) / 2, weights) == pytest.approx(
        largest_pattern_share(cov, weights)
    )


def test_scaling_weights_does_not_change_share():
    cov, weights = generic_case()
    assert largest_pattern_share(cov, 3 * weights) == pytest.approx(largest_pattern_share(cov, weights))


def test_share_catches_what_minimum_torsion_misses():
    # The pitch example: torsion reads 10 balanced bets, but nearly all the risk is one move
    cov = equicorrelated(0.90, np.linspace(0.15, 0.40, N))
    weights = risk_parity_weights(cov)
    assert minimum_torsion_bets(cov, weights) == pytest.approx(N)
    assert largest_pattern_share(cov, weights) > 0.99
