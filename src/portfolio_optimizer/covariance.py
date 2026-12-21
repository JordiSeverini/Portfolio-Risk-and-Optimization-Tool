"""Covariance estimate: the input to every other step.

Takes a table of daily prices (one row per date, one column per asset) and
estimates the annualized covariance matrix of the assets' returns, using the
plain sample estimate over a fixed window of recent days.
"""

import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def daily_returns(prices):
    """Daily returns from a table of prices.

    Dates where any asset has no price are dropped first, so every asset's
    returns cover exactly the same days. A return is today's price divided by
    the previous kept day's price, minus 1.

    prices: DataFrame, one row per date, one column per asset.
    Returns a DataFrame of daily returns.
    """
    # Safety check turn prices into a pd.DataFrame sorted in ascending Date order, Drop NA values
    prices = pd.DataFrame(prices).sort_index().dropna()
    # Checks if any values in prices <= 0, would indicate bad data 
    if (prices <= 0).any().any():
        raise ValueError("prices must be positive")
    # pct.change() calculates the pct change between each day
    # r_t = ( P_t / P_{t-1}) - 1
    # The first row has no previous day to compare to, so it comes out empty iloc[1:]
    # Returns a pd.DataFrame of daily % change returns
    return prices.pct_change().iloc[1:]


def sample_covariance(returns, window=504): 
    
    """Annualized sample covariance of the most recent `window` days of returns.

    504 trading days is about two years. Daily covariance is multiplied by 252
    trading days to put it in yearly units.

    returns: DataFrame from daily_returns. window: number of days to use.
    Returns a DataFrame with the asset names on both axes.
    """
    # Oldest first, so tail() below takes the most recent days
    returns = pd.DataFrame(returns).sort_index().dropna()
    if len(returns) < window:
        raise ValueError(f"need {window} days of returns, only {len(returns)} available")
    if window <= returns.shape[1]:
        # Fewer days than assets gives a matrix that can't be inverted
        raise ValueError(f"window ({window}) must be larger than the number of assets ({returns.shape[1]})")
    # * 252 converts daily units to yearly
    return returns.tail(window).cov() * TRADING_DAYS_PER_YEAR

# This is a shortcut: prices go in, the covariance matrix comes out. Later steps (the backtest and the holdings check) call this one.
def estimate_covariance(prices, window=504):
    """Prices in, annualized covariance out: daily_returns then sample_covariance."""
    return sample_covariance(daily_returns(prices), window)
