"""Optimizers: each takes a covariance matrix and returns one weight per asset.

Weights are fractions of capital that sum to 1. A negative
weight is a short position.

- constrained_min_variance: THE DELIVERABLE. Lowest variance within three
  limits the fund sets: a diversification floor, position limits and an
  exposure cap.
- min_variance (benchmark): the unconstrained minimum-variance portfolio,
  by formula. Shows what the limits add.
- equal_weight (benchmark): 1/N in every asset. Needs no estimates at all.

Units follow the covariance matrix: nothing is annualized here.
"""

import numpy as np
from scipy.optimize import minimize

from portfolio_optimizer.diversification import _bets_from_shares, minimum_torsion

# Ways to count bets for the diversification floor, see constrained_min_variance
BETS_MEASURES = ("torsion", "pca")

# How far past a limit the solver's answer may land and still count as meeting it
TOLERANCE = 1e-6
# Extra solver starts on top of equal weights, see constrained_min_variance
RANDOM_STARTS = 4


class InfeasibleLimits(ValueError):
    """No portfolio meets all the limits at once."""


def equal_weight(n):
    """Equal weights: n weights, each 1/n."""
    return np.full(n, 1 / n)


def min_variance(cov):
    """Weights with the lowest portfolio variance, subject only to summing to 1.

    Closed form: w = inv(cov) @ 1 / (1' @ inv(cov) @ 1). Weights may be negative.

    cov: (N, N) covariance matrix, must be invertible.
    """
    cov = np.asarray(cov, dtype=float)

    ones = np.ones(len(cov))
    # solve rather than inv: same answer, more accurate and cheaper
    x = np.linalg.solve(cov, ones)
    return x / x.sum()


def constrained_min_variance(cov, *, min_bets, max_position, max_gross, bets_measure="torsion"):
    """Weights with the lowest portfolio variance that meet the fund's three limits.

    - min_bets: diversification floor. The portfolio must hold at least this many
      independent bets, counted with the measure chosen by bets_measure.
    - max_position: position limit. No single weight above this share of capital,
      long or short. 0.2 means every weight stays between -0.2 and +0.2.
    - max_gross: exposure cap. Longs plus shorts, sum(|w|), at most this multiple
      of capital. 1.0 rules out shorting; 1.5 allows 125% long and 25% short.
    - bets_measure: how the floor counts bets, as in M1's diversification.py.
      "torsion" (the default): minimum_torsion_bets. Stable under estimation noise
        and leaves an evenly spread portfolio alone. On its own it would count 100%
        in one asset of a highly correlated group as several bets; max_position is
        what rules that portfolio out.
      "pca": effective_number_of_bets. Sees highly correlated assets as one bet, but
        counts an evenly spread portfolio of correlated assets as about 1 bet, so a
        floor pushes the solver into long/short tilts. Kept so the backtest can
        compare the two.

    Weights sum to 1. Solved numerically with scipy's SLSQP, starting from equal
    weights (plus a few fixed extra starts, since the bets floor is non-convex).
    Raises InfeasibleLimits if no portfolio meeting all the limits is found, rather
    than returning one that breaks them.

    cov: (N, N) covariance matrix, must be invertible.
    """
    cov = np.asarray(cov, dtype=float)
    n = len(cov)
    if bets_measure not in BETS_MEASURES:
        raise ValueError(f"bets_measure must be one of {BETS_MEASURES}, got {bets_measure!r}")

    # Limits that rule out every portfolio, whatever the covariance matrix
    if max_position * n < 1:
        raise InfeasibleLimits(f"{n} positions of at most {max_position} can't add up to 1")
    if max_gross < 1:
        raise InfeasibleLimits(f"weights summing to 1 need gross exposure of at least 1, cap is {max_gross}")
    if min_bets > n:
        raise InfeasibleLimits(f"{n} assets can't hold more than {n} bets, floor is {min_bets}")

    # The torsion matrix and the principal components depend only on the covariance,
    # so they are computed once, not on every step of the solver. The two branches
    # below are the same calculations as minimum_torsion_bets and effective_number_of_bets.
    if bets_measure == "torsion":
        t = minimum_torsion(cov)
    else:
        eigvals, eigvecs = np.linalg.eigh(cov)

    def bets(w):
        total = w @ cov @ w
        # All-zero weights hold no bets. The solver can probe them in passing.
        if total <= 0:
            return 0.0
        if bets_measure == "torsion":
            exposures = np.linalg.solve(t.T, w)
            shares = exposures * (t @ cov @ w) / total
        else:
            exposures = eigvecs.T @ w
            shares = exposures**2 * eigvals / total
        return _bets_from_shares(shares)

    # |w| has a kink at zero that SLSQP handles badly, so each weight is split into
    # a long part and a short part, both >= 0: w = long - short.
    # Then gross exposure is sum(long + short), which is smooth.
    def weights(x):
        return x[:n] - x[n:]

    # Variance is rescaled to be near 1, which helps the solver converge
    scale = 1 / np.mean(np.diag(cov))

    def variance(x):
        w = weights(x)
        return scale * (w @ cov @ w)

    def variance_gradient(x):
        g = 2 * scale * (cov @ weights(x))
        return np.concatenate([g, -g])

    # "eq" must equal 0, "ineq" must be >= 0
    constraints = [
        # Fully invested in the mix: weights add up to 1
        {"type": "eq", "fun": lambda x: weights(x).sum() - 1},
        # Exposure cap: longs plus shorts, sum(long + short parts), at most max_gross
        {"type": "ineq", "fun": lambda x: max_gross - x.sum()},
        # Diversification floor: at least min_bets independent bets
        {"type": "ineq", "fun": lambda x: bets(weights(x)) - min_bets},
    ]
    # Position limit: each long part and each short part is between 0 and max_position,
    # so each weight is between -max_position and +max_position
    bounds = [(0, max_position)] * (2 * n)

    def broken_limits(w):
        """Which limits w breaks, checked directly rather than trusting the solver."""
        broken = []
        if abs(w.sum() - 1) > TOLERANCE:
            broken.append(f"weights sum to {w.sum():.6f}, not 1")
        if np.abs(w).max() > max_position + TOLERANCE:
            broken.append(f"largest position {np.abs(w).max():.4f} is above {max_position}")
        if np.abs(w).sum() > max_gross + TOLERANCE:
            broken.append(f"gross exposure {np.abs(w).sum():.4f} is above {max_gross}")
        if bets(w) < min_bets - TOLERANCE:
            broken.append(f"{bets(w):.4f} bets is below the floor of {min_bets}")
        return broken

    # The bets floor makes this a non-convex problem, so SLSQP can stop at a local
    # answer, or fail to find a portfolio that does exist. It starts from equal
    # weights as planned, then from the unconstrained answer (often close when the
    # limits are loose), plus a few fixed random long-only starts as a safety net.
    # The lowest-variance answer that meets every limit wins.
    rng = np.random.default_rng(0)
    starts = [equal_weight(n), min_variance(cov)] + [rng.dirichlet(np.ones(n)) for _ in range(RANDOM_STARTS)]

    best, best_variance, failures = None, np.inf, []
    for start in starts:
        result = minimize(
            variance, np.clip(np.concatenate([start, -start]), 0, max_position), jac=variance_gradient,
            method="SLSQP", bounds=bounds, constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-12},
        )
        w = weights(result.x)
        broken = broken_limits(w)
        if broken:
            failures.append(broken)
        elif w @ cov @ w < best_variance:
            best, best_variance = w, w @ cov @ w

    if best is None:
        raise InfeasibleLimits("no portfolio found that meets all the limits: " + "; ".join(failures[0]))
    return best
