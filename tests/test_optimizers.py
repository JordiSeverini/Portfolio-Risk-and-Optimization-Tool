"""Known-answer tests for the optimizers: constrained minimum variance and its two benchmarks."""

import numpy as np
import pytest

from portfolio_optimizer.diversification import effective_number_of_bets, minimum_torsion_bets
from portfolio_optimizer.optimizers import (
    InfeasibleLimits,
    constrained_min_variance,
    equal_weight,
    min_variance,
)


def equicorrelated(rho, vols):
    """Covariance matrix where every pair of assets has correlation rho."""
    vols = np.asarray(vols, dtype=float)
    corr = np.full((len(vols), len(vols)), rho) + (1 - rho) * np.eye(len(vols))
    return np.outer(vols, vols) * corr


def generic_cov(n=10, seed=42):
    """A realistic covariance matrix with unequal risks."""
    factors = np.random.default_rng(seed).normal(size=(n, 3 * n))
    return factors @ factors.T / (3 * n) * 0.20**2


def variance(cov, weights):
    return weights @ cov @ weights


# Equal weight

def test_equal_weight_is_one_over_n():
    weights = equal_weight(4)
    assert weights == pytest.approx([0.25] * 4)
    assert weights.sum() == pytest.approx(1)


# Minimum variance

def test_min_variance_sums_to_one():
    assert min_variance(generic_cov()).sum() == pytest.approx(1)


def test_uncorrelated_assets_weighted_by_inverse_variance():
    # Two independent assets, 20% and 30% volatility
    weights = min_variance(np.diag([0.04, 0.09]))
    expected = (1 / 0.04) / (1 / 0.04 + 1 / 0.09)
    assert weights == pytest.approx([expected, 1 - expected])
    assert weights == pytest.approx([0.6923, 0.3077], abs=1e-4)


def test_identical_assets_get_equal_weights():
    cov = equicorrelated(0.3, np.full(4, 0.2))
    assert min_variance(cov) == pytest.approx(equal_weight(4))


def test_nothing_beats_it():
    cov = generic_cov()
    n = len(cov)
    best = variance(cov, min_variance(cov))
    assert best <= variance(cov, equal_weight(n))
    for seed in range(5):
        weights = np.random.default_rng(seed).normal(size=n)
        weights /= weights.sum()
        assert best < variance(cov, weights)


def test_shorts_the_riskier_asset_when_correlation_is_high():
    # 20% and 30% volatility, correlation 0.9: shorting the riskier asset hedges the safer one
    vols = np.array([0.20, 0.30])
    cov = np.outer(vols, vols) * np.array([[1, 0.9], [0.9, 1]])
    weights = min_variance(cov)
    assert weights[1] < 0
    assert weights.sum() == pytest.approx(1)


def test_accepts_a_pandas_dataframe():
    pd = pytest.importorskip("pandas")
    cov = generic_cov()
    assert min_variance(pd.DataFrame(cov)) == pytest.approx(min_variance(cov))


# Constrained minimum variance
#
# Most tests use highly_correlated(): ten assets at 0.9 correlation with volatility
# from 15% to 40%. Unconstrained, minimum variance puts 97% in the safest asset,
# shorts the riskiest ones, runs about 260% gross and holds about 4.3 bets by
# minimum torsion (6.9 by principal components), so every limit below actually
# changes the answer. Equal weight on these assets is about 1 bet by principal
# components: they all ride one market move.

LOOSE = dict(min_bets=1, max_position=10, max_gross=100)

# The floor can count bets two ways; each test names the function that matches
MEASURES = [
    pytest.param("torsion", minimum_torsion_bets, id="torsion"),
    pytest.param("pca", effective_number_of_bets, id="pca"),
]


def highly_correlated():
    return equicorrelated(0.9, np.linspace(0.15, 0.40, 10))


def gross(weights):
    return np.abs(weights).sum()


def test_loose_limits_give_the_unconstrained_answer():
    for cov in (generic_cov(), highly_correlated()):
        weights = constrained_min_variance(cov, **LOOSE)
        assert weights == pytest.approx(min_variance(cov), abs=1e-5)


def test_uncorrelated_assets_weighted_by_inverse_variance_within_loose_limits():
    weights = constrained_min_variance(np.diag([0.04, 0.09]), **LOOSE)
    assert weights == pytest.approx([0.6923, 0.3077], abs=1e-4)


def test_position_limit_holds():
    weights = constrained_min_variance(highly_correlated(), min_bets=1, max_position=0.4, max_gross=100)
    assert weights.sum() == pytest.approx(1)
    assert np.abs(weights).max() <= 0.4 + 1e-6
    # It binds: unconstrained wants 97% in one asset
    assert np.abs(weights).max() == pytest.approx(0.4, abs=1e-6)


def test_exposure_cap_holds():
    weights = constrained_min_variance(highly_correlated(), min_bets=1, max_position=10, max_gross=2)
    assert weights.sum() == pytest.approx(1)
    assert gross(weights) <= 2 + 1e-6
    assert gross(weights) == pytest.approx(2, abs=1e-6)


def test_exposure_cap_of_one_means_no_shorts():
    weights = constrained_min_variance(highly_correlated(), min_bets=1, max_position=10, max_gross=1)
    assert weights.min() >= -1e-6


@pytest.mark.parametrize("measure, bets", MEASURES)
def test_diversification_floor_holds(measure, bets):
    cov = highly_correlated()
    weights = constrained_min_variance(cov, min_bets=8, max_position=10, max_gross=100, bets_measure=measure)
    assert weights.sum() == pytest.approx(1)
    assert bets(cov, weights) >= 8 - 1e-6
    # It binds: unconstrained holds about 4.3 bets by torsion, 6.9 by principal components
    assert bets(cov, weights) == pytest.approx(8, abs=1e-4)


@pytest.mark.parametrize("measure, bets", MEASURES)
def test_all_three_limits_hold_together(measure, bets):
    cov = highly_correlated()
    weights = constrained_min_variance(cov, min_bets=8, max_position=0.4, max_gross=3, bets_measure=measure)
    assert weights.sum() == pytest.approx(1)
    assert np.abs(weights).max() <= 0.4 + 1e-6
    assert gross(weights) <= 3 + 1e-6
    assert bets(cov, weights) >= 8 - 1e-6


def test_default_floor_is_minimum_torsion():
    cov = highly_correlated()
    limits = dict(min_bets=8, max_position=0.4, max_gross=3)
    assert constrained_min_variance(cov, **limits) == pytest.approx(
        constrained_min_variance(cov, **limits, bets_measure="torsion")
    )


def test_unknown_bets_measure_raises():
    with pytest.raises(ValueError):
        constrained_min_variance(highly_correlated(), **LOOSE, bets_measure="entropy")


def test_torsion_floor_leaves_an_evenly_spread_portfolio_alone():
    # Ten identical assets at 0.6 correlation: equal weight is both the lowest-variance
    # portfolio and as spread out as it gets (10 bets by minimum torsion), so even a
    # high floor shouldn't change it.
    cov = equicorrelated(0.6, np.full(10, 0.2))
    weights = constrained_min_variance(cov, min_bets=8, max_position=0.3, max_gross=1.5)
    assert weights == pytest.approx(equal_weight(10), abs=1e-5)


def test_pca_floor_pushes_an_evenly_spread_portfolio_into_shorts():
    # The trade-off behind the torsion default. Principal components count equal weight
    # on these assets as 1 bet, so even a floor of 2 forces long/short tilts that raise
    # variance above equal weight's.
    cov = equicorrelated(0.6, np.full(10, 0.2))
    weights = constrained_min_variance(cov, min_bets=2, max_position=0.3, max_gross=1.5, bets_measure="pca")
    assert effective_number_of_bets(cov, weights) >= 2 - 1e-6
    assert -weights[weights < 0].sum() > 0.1
    assert variance(cov, weights) > variance(cov, equal_weight(10)) * 1.1


def test_position_limit_stops_concentration_a_torsion_floor_would_allow():
    # Minimum torsion's known weakness: on highly correlated assets it counts a portfolio
    # that is almost all one asset as about 8 bets. Long-only with no position limit, a
    # floor of 3 lets that portfolio through. The position limit is what rules it out.
    cov = highly_correlated()
    unlimited = constrained_min_variance(cov, min_bets=3, max_position=10, max_gross=1)
    assert minimum_torsion_bets(cov, unlimited) >= 3 - 1e-6
    assert unlimited.max() > 0.9
    limited = constrained_min_variance(cov, min_bets=3, max_position=0.3, max_gross=1)
    assert minimum_torsion_bets(cov, limited) >= 3 - 1e-6
    assert limited.max() <= 0.3 + 1e-6


def test_limits_never_beat_the_unconstrained_variance():
    cov = highly_correlated()
    best = variance(cov, min_variance(cov))
    for limits in (
        dict(min_bets=1, max_position=0.4, max_gross=100),
        dict(min_bets=1, max_position=10, max_gross=2),
        dict(min_bets=8, max_position=10, max_gross=100),
        dict(min_bets=8, max_position=0.4, max_gross=3),
    ):
        assert variance(cov, constrained_min_variance(cov, **limits)) >= best - 1e-12


def test_accepts_a_pandas_dataframe_with_limits():
    pd = pytest.importorskip("pandas")
    cov = highly_correlated()
    limits = dict(min_bets=8, max_position=0.4, max_gross=3)
    assert constrained_min_variance(pd.DataFrame(cov), **limits) == pytest.approx(
        constrained_min_variance(cov, **limits)
    )


@pytest.mark.parametrize("limits", [
    pytest.param(dict(min_bets=1, max_position=0.05, max_gross=100), id="positions-too-small-to-sum-to-1"),
    pytest.param(dict(min_bets=1, max_position=10, max_gross=0.9), id="exposure-cap-below-1"),
    pytest.param(dict(min_bets=11, max_position=10, max_gross=100), id="more-bets-than-assets"),
])
def test_impossible_limits_raise(limits):
    with pytest.raises(InfeasibleLimits):
        constrained_min_variance(highly_correlated(), **limits)


def test_limits_that_conflict_raise():
    # Two independent assets, 10% and 20% volatility. The most bets come from
    # equal risk, which needs weights 2/3 and 1/3. Capping positions at 0.6 caps
    # the count at about 1.92, so a floor of 1.95 can't be met. Each limit alone
    # can be met; together they can't.
    cov = np.diag([0.01, 0.04])
    with pytest.raises(InfeasibleLimits):
        constrained_min_variance(cov, min_bets=1.95, max_position=0.6, max_gross=100)


def test_long_only_on_highly_correlated_assets_cant_reach_three_pca_bets():
    # Without shorts there is no way to hedge out the shared market move, so by
    # principal components any long-only mix of these assets is under 2 bets: ten
    # correlated holdings are not ten bets. (Minimum torsion reads these differently,
    # see test_position_limit_stops_concentration_a_torsion_floor_would_allow.)
    with pytest.raises(InfeasibleLimits):
        constrained_min_variance(highly_correlated(), min_bets=3, max_position=10, max_gross=1, bets_measure="pca")


def test_loosening_a_limit_never_makes_it_worse():
    # The bets floor makes the problem non-convex, so a solver can get stuck and do
    # worse with looser limits. Any portfolio that meets the tighter cap also meets
    # the looser one, so the looser answer must be at least as good.
    cov = highly_correlated()
    tight = constrained_min_variance(cov, min_bets=9.5, max_position=10, max_gross=3)
    loose = constrained_min_variance(cov, min_bets=9.5, max_position=10, max_gross=100)
    assert variance(cov, loose) <= variance(cov, tight) + 1e-12
