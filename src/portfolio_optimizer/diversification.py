"""Diversification measurement: effective number of bets.

Two versions, which differ in what counts as a "bet":
- minimum_torsion_bets: minimum-torsion factors (Meucci, Santangelo & Deguest, 2015).
  THE DEFAULT. Use this one for the optimizer's diversification floor and in reports.
  It stays stable under estimation noise and doesn't count a duplicated asset as a new bet.
  Known weakness: it spreads shared risk across the holdings, so highly correlated
  assets read as many bets, even 100% in one of them (about 8 out of 10 at 0.9
  correlation). The optimizer's position limit is what rules that portfolio out.
- effective_number_of_bets: principal components (Meucci, 2009). Kept for comparison,
  and available to the optimizer's floor through bets_measure="pca".
  It sees that highly correlated assets are one bet, but its answer can jump on tiny
  noise when several patterns are similar in size, and it counts an evenly spread
  portfolio of correlated assets as about 1 bet.

largest_pattern_share complements the default: minimum torsion spreads shared risk
across the holdings, so it can't tell when they all ride one market-wide move.
"""

import numpy as np


def effective_number_of_bets(cov, weights):
    """How many independent bets a portfolio contains, using principal components.

    Reads 1 when all the risk comes from one source, and N when it is spread
    evenly over N independent sources.

    cov: (N, N) covariance matrix. weights: (N,) portfolio weights.
    """
    cov = np.asarray(cov, dtype=float)
    weights = np.asarray(weights, dtype=float)

    # Principal components: cov = E @ diag(eigvals) @ E.T
    eigvals, eigvecs = np.linalg.eigh(cov)
    # How much the portfolio is exposed to each component
    exposures = eigvecs.T @ weights
    # Each component's share of portfolio variance; the shares sum to 1
    shares = exposures**2 * eigvals / (weights @ cov @ weights)
    return _bets_from_shares(shares)


def minimum_torsion_bets(cov, weights):
    """How many independent bets a portfolio contains, using minimum-torsion factors.

    The factors are uncorrelated versions of the assets themselves, chosen to stay
    as close to the assets as possible. Unlike principal components, they don't
    depend on an arbitrary choice of directions when risks are similar in size.

    cov: (N, N) covariance matrix, must be invertible. weights: (N,) portfolio weights.
    """
    cov = np.asarray(cov, dtype=float)
    weights = np.asarray(weights, dtype=float)

    t = minimum_torsion(cov)
    # Factors are t @ returns, so returns = inv(t) @ factors: exposures = inv(t).T @ weights
    exposures = np.linalg.solve(t.T, weights)
    # Each factor's share of portfolio variance; the shares sum to 1
    shares = exposures * (t @ cov @ weights) / (weights @ cov @ weights)
    return _bets_from_shares(shares)


def largest_pattern_share(cov, weights):
    """Share of portfolio variance that comes from the largest market-wide move.

    Near 1 means one market-wide move drives almost all the risk, however balanced the
    holdings look. Near 0 means the portfolio barely follows it (e.g. hedged long/short).

    The move is the largest pattern in the *correlations*, so every stock counts
    equally. Taken from the covariance instead, a single very volatile stock can be
    the "largest pattern" on its own, and the share then measures that stock rather
    than the market.

    The share is the portfolio's R-squared on that move: of the portfolio's variance,
    how much the move explains. Only meaningful when the largest pattern clearly
    dominates: if the two largest are close in size, which one counts is arbitrary.

    cov: (N, N) covariance matrix. weights: (N,) portfolio weights.
    """
    cov = np.asarray(cov, dtype=float)
    weights = np.asarray(weights, dtype=float)
    vols = np.sqrt(np.diag(cov))

    # eigh sorts eigenvalues smallest first, so the largest pattern is the last column
    _, eigvecs = np.linalg.eigh(cov / np.outer(vols, vols))
    move = eigvecs[:, -1] / vols    # the pattern as a mix of returns
    shared = weights @ cov @ move   # covariance of the portfolio with the move
    return float(shared**2 / ((move @ cov @ move) * (weights @ cov @ weights)))


def minimum_torsion(cov, max_iter=10_000, tol=1e-12):
    """Torsion matrix t: the factors t @ returns are uncorrelated and as close to the assets as possible.

    Exact algorithm from Meucci, Santangelo & Deguest (2015). Raises
    numpy.linalg.LinAlgError if the covariance matrix isn't invertible.
    """
    cov = np.asarray(cov, dtype=float)
    vols = np.sqrt(np.diag(cov))
    corr = cov / np.outer(vols, vols)
    corr_root = _sqrtm_psd(corr)

    # Fixed-point iteration on a diagonal scaling d, from the paper's appendix
    d = np.ones(len(cov))
    prev = np.inf
    for _ in range(max_iter):
        u = _sqrtm_psd(np.diag(d) @ corr @ np.diag(d))
        q = np.linalg.solve(u, np.diag(d))
        d = np.diag(q @ corr)
        pi = np.diag(d) @ q
        dist = np.linalg.norm(corr_root - pi)
        if abs(prev - dist) <= tol * max(dist, 1.0) * len(cov):
            break
        prev = dist
    # Back from correlation units to return units
    return np.diag(vols) @ pi @ np.diag(1 / vols)


def _bets_from_shares(shares):
    """Turn risk shares into a count: exp of their entropy."""
    # Zero shares contribute nothing; rounding can also leave tiny negatives
    shares = shares[shares > 0]
    return float(np.exp(-np.sum(shares * np.log(shares))))


def _sqrtm_psd(a):
    """Symmetric square root of a positive semi-definite matrix."""
    eigvals, eigvecs = np.linalg.eigh(a)
    return eigvecs @ np.diag(np.sqrt(np.clip(eigvals, 0, None))) @ eigvecs.T
