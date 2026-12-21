# Portfolio optimizer

A Python tool that shows how risky and how diversified a portfolio really is, checks a trade before it's placed, and builds a lower-risk version of the same portfolio within limits the user sets.

It was designed for long/short equity portfolio managers and reads Bloomberg exports. Bloomberg data is licensed, so none is included here: everything in this repository runs on synthetic data, so you can try it without a Terminal.

## Try it

Needs Python 3.11 or later.

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell
# source .venv/bin/activate         # macOS / Linux
pip install -e .[dev]
python scripts/demo.py
```

The demo invents twelve stocks, then runs the full holdings check and a two-year backtest in well under a minute. From its report:

```
                 current    proposed   optimized
Volatility        15.55%      14.31%       8.00%
Bets                8.28        8.65        9.21
Largest move         86%         87%         90%
Invested           80.0%       80.0%       64.4%
Gross              0.90x       0.90x       0.67x
```

The demo's prices have no expected return built in, so its backtest Sharpe ratios and pass/fail results are noise. It shows what the report looks like and that every step runs end to end, not how the strategy performs. The seed has not been tuned to make it pass.

## Results on a real portfolio

The tool was run on the Dalhousie Investment Society's long/short paper portfolio (31 stocks, November 2026) with Bloomberg data, which can't be shared here. In the monthly walk-forward backtest, every portfolio scaled to the same volatility target:

| Portfolio | Sharpe ratio | Max drawdown | Turnover |
|---|---|---|---|
| **Constrained (this tool)** | **1.91** | **−5.4%** | **3.5%** |
| Unconstrained minimum variance | 1.56 | −6.1% | 5.3% |
| Equal weight | 1.66 | −6.0% | 0.6% |
| S&P 500 (SPY) at the same target | 0.71 | −7.7% | — |

The constrained portfolio passed all four success criteria against unconstrained minimum variance: lower volatility, a shallower drawdown, 34% lower turnover and a better Sharpe ratio. Each benchmark answers its own question: are the limits worth it (unconstrained minimum variance), does the optimizer beat spreading money evenly (equal weight), and is the approach worth a fund's time at all (the market at equal risk). The backtest uses today's holdings as its universe, which flatters these numbers, the market comparison most of all (see Limitations).

## The problem

Holding many stocks doesn't make a portfolio diversified. Ten stocks that all follow oil are close to one bet. Standard minimum-variance optimization has the opposite weakness: left alone, it concentrates in whatever looked calm recently and stacks long/short pairs that only cancel out on paper.

This tool measures diversification directly, and makes it a constraint.

## The approach

- **No return forecasts.** Expected returns are hard to estimate and dominate the errors in classic mean-variance optimization, so the optimizer uses only the covariance.
- **Effective number of bets.** Minimum torsion (Meucci, Santangelo & Deguest, 2015) splits the portfolio's risk into independent pieces, one per stock, and the entropy of their shares gives the number of independent bets.
- **A diversification floor inside the optimizer.** It minimizes variance subject to a minimum number of bets, a position limit and a cap on longs plus shorts. The floor is non-convex, so it's solved with SLSQP from several starting points, and the result is checked against every limit.
- **A second measure for the first one's blind spot.** Minimum torsion can miss a market-wide move that every stock shares, so the report also shows how much of the risk comes from that one move.
- **Volatility targeting without borrowing.** The mix is scaled to a target, with the rest in cash.
- **Walk-forward backtest.** Each month uses only the two years of data before it, and is compared with unconstrained minimum variance, equal weight and, optionally, market indices at equal risk.

## Two design decisions

**Minimum torsion instead of PCA for the floor.** PCA counts an evenly spread portfolio of correlated stocks as about one bet, so using it as a floor pushes the optimizer into long/short tilts. Minimum torsion doesn't, and it's stable when the data changes slightly. PCA is still available with `--bets-measure pca`.

**Measuring the market move from correlations, not covariance.** The first version took the largest pattern in the covariance. One very volatile stock can become that pattern on its own, so the figure described the stock instead of the market. Correlations count every stock equally. There's a test for exactly this case.

## Code

| Module | What it does |
|---|---|
| `diversification.py` | Effective number of bets, and the share of risk in the market-wide move |
| `covariance.py` | Daily returns and the annualized covariance |
| `optimizers.py` | Constrained minimum variance, plus the two benchmark portfolios |
| `scaling.py` | Sizes a portfolio to a volatility target |
| `data.py` | Price loading, the Bloomberg template and synthetic prices |
| `metrics.py`, `backtest.py` | Volatility, drawdown, Sharpe, turnover and bets, month by month |
| `report.py` | Reads the holdings and writes the report |

Run the tests with `pytest`. They use made-up data only, and check results against cases with known answers, including that the backtest can't see the future.

[docs/usage.md](docs/usage.md) covers every option and the Bloomberg workflow.

## Limitations

- The covariance is the plain sample estimate. Shrinkage (Ledoit-Wolf) would be less noisy.
- Options are listed but left out of the risk measures.
- The backtest uses today's stocks as its universe, which is slightly optimistic, and ignores trading costs.

This is a risk tool, not investment advice.

## Credits

Designed and directed by Jordi Severini for the Dalhousie Investment Society's Bluenose Intelligence team. The code was written with Claude Code; I chose the methods, reviewed every module and validated the results against the test suite.
