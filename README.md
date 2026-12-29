# EUR/USD Intraday Flow Research

A personal quantitative research write-up and open-source Python validation toolkit documenting an 11-year study of intraday institutional order-flow effects in EUR/USD (2016–2026).

> **Important disclosure:** All performance figures in this repository are **historical backtests** on Dukascopy 1-minute bid/ask data. Demo forward testing began on **28 December 2026**; no real money has been traded. **The exact entry/exit clocks, conditioning filters, trade directions, stop distance, and position-sizing percentages are withheld** because the strategy is currently being forward-tested. This repository publishes the research process, statistical controls, honest results (including what failed), and a working validation toolkit demonstrated on a public placeholder strategy.

## Headline results

The research split 11 years of EUR/USD 1-minute bid/ask data into an **in-sample development window (2016–2023, 2,075 weekdays)** and a **sealed out-of-sample holdout (2024–2026, 773 weekdays)** that was not touched until all rules and pass/fail gates were frozen.

On the sealed 2024–2026 holdout (1,488 trades, Sleeve A with a wide disaster stop), the strategy **passed all 5/5 pre-registered gates**:

| Period & Cost Regime | Trades | Total P&L (pips) | Daily Sharpe | Max Drawdown (pips) | Positive Years |
|---|---:|---:|---:|---:|---:|
| **In-sample (2016–2023) — Mid (0 spread)** | 3,942 | +4,901.8 | 3.17 | 182.3 | 8 / 8 |
| **In-sample (2016–2023) — Actual bid/ask** | 3,942 | +3,815.6 | 2.47 | 192.6 | 8 / 8 |
| **In-sample (2016–2023) — 0.5-pip stress** | 3,942 | +2,930.8 | 1.90 | 206.8 | 8 / 8 |
| **Sealed holdout (2024–2026) — Mid (0 spread)** | 1,488 | **+901.2** | **1.90** | **108.0** | **3 / 3** |
| **Sealed holdout (2024–2026) — Actual bid/ask** | 1,488 | **+477.5** | **1.01** | **145.0** | **2 / 3** |
| **Sealed holdout (2024–2026) — 0.5-pip stress** | 1,488 | +157.2 | 0.33 | 254.5 | 2 / 3 |

*Note: In-sample figures above include the same disaster stop and event-skip rule used in the sealed holdout. Unstopped in-sample Sleeve A figures (used for the baseline permutation and Monte Carlo tables below) are +5,166.8 pips mid (Sharpe 3.26) and +4,094.9 pips actual bid/ask (Sharpe 2.58).*

![EUR/USD Sleeve A cumulative daily P&L 2016–2026](results/charts/equity_curve_2016_2026.png)

## 1. Dataset and leakage control

- **Source:** Dukascopy Bank historical 1-minute **bid and ask** candles for EUR/USD.
- **Coverage:** 3 January 2016 to 23 December 2026 (**4,091,306 one-minute bars**).
- **Data quality checks:** zero nulls, zero duplicate timestamps, zero OHLC integrity errors, and zero negative spreads. Median spread is **0.3 pips** (mean 0.41 pips, 99th percentile 2.8 pips). Every gap over 6 hours corresponds to a normal weekend or Christmas/New Year market closure.
- **Strict holdout firewall:** During all exploratory analysis, hypothesis pruning, permutation testing, Monte Carlo sizing, cross-pair checks, and stop-loss testing, data from 2024–2026 was filtered out on read. It was unsealed once, after rules and quantitative pass/fail gates were fixed in advance.

## 2. Strategy structure (high-level)

Rather than relying on a single indicator, the study combines three distinct, low-correlation intraday legs into **Sleeve A** (all pairwise daily P&L correlations between legs were within ±0.01 in-sample):

- **Leg 1:** a ~1-hour USD session-flow trade around the US midday, conditioned on a calendar/event filter. (An unfiltered every-weekday variant was tracked alongside it as **Sleeve B**.)
- **Leg 2:** a short-horizon (<30 min) follow-on trade.
- **Leg 3:** a benchmark fixing-related flow trade.

Exact entry/exit minutes, trade directions, event filters, conditioning thresholds, disaster-stop distance, and position-sizing rules are withheld while forward testing is underway.

## 3. Research methodology

The aim was to separate structural intraday order-flow effects from data-mined noise:

1. **Permutation (luck) tests (`toolkit/permutation.py`):**
   - *Sign-flip test (5,000 permutations):* randomly flips trade directions (+1/−1) each day to test whether directional skill beats a symmetric null. In-sample Sleeve A achieved **p = 0.0002** across mid, actual bid/ask, and 0.5-pip stress (observed Sharpe 3.26 / 2.58 / 2.02 vs null 99th percentile ~0.80–0.84).
   - *Random-clock test (5,000 permutations):* randomly shifts entry times across the day while preserving holding horizons and trade frequency. In-sample Sleeve A sat at the **100th percentile** of the null distribution (**p = 0.0002** across all three cost regimes).
2. **Circular block-bootstrap Monte Carlo (`toolkit/monte_carlo.py`):**
   - Resampled 5-trading-day blocks across 10,000 simulated paths (1-year and 3-year horizons) to estimate realistic drawdown and underwater distributions before unsealing holdout. On actual bid/ask, the 3-year simulated 95th-percentile max drawdown was **215.0 pips**, which was adopted directly as the pre-registered holdout drawdown cap.
3. **Transaction-cost sensitivity (`toolkit/costs.py`):**
   - Every leg and sleeve was evaluated under three regimes: zero-spread mid, actual historical Dukascopy bid/ask (buying at ask, selling at bid), and a conservative **0.5-pip-per-trade** stress test.
4. **Multiple-testing awareness (`toolkit/costs.py`):**
   - Exploratory ideas were logged, failed hypotheses were kept in the record rather than discarded silently, and the toolkit includes a Deflated Sharpe Ratio helper (Bailey & López de Prado) to adjust for the number of variants tested.

## 4. Detailed results

### 4.1 Pre-registered sealed holdout gates (2024–2026)

All five gates were fixed before 2024–2026 data was loaded (full table in `results/holdout_2024_2026_gates.csv`):

| Pre-registered Gate (Sleeve A) | Threshold | Observed (Mid) | Observed (Bid/Ask) | Result |
|---|---|---:|---:|:---:|
| Positive total P&L (mid) | > 0 pips | +901.2 pips | — | **PASS** |
| Positive total P&L (actual bid/ask) | > 0 pips | — | +477.5 pips | **PASS** |
| Daily Sharpe ratio | ≥ 1.00 bid/ask or ≥ 1.30 mid | 1.90 | 1.01 | **PASS** |
| Positive calendar years | ≥ 2 of 3 years | 3 / 3 | 2 / 3 | **PASS** |
| Maximum drawdown | ≤ 215 pips (MC 95th pct cap) | 108.0 pips | 145.0 pips | **PASS** |

### 4.2 Year-by-year sealed holdout (Sleeve A)

| Year | Valid Days | Trades | Mid P&L (pips) | Mid Sharpe | Bid/Ask P&L (pips) | Bid/Ask Sharpe | 0.5-Pip Stress (pips) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2024 | 260 | 513 | +413.2 | 2.76 | +309.7 | 2.07 | +156.7 |
| 2025 | 259 | 503 | +368.1 | 1.95 | +179.3 | 0.95 | +116.6 |
| 2026 | 254 | 472 | +119.9 | 0.92 | −11.5 | −0.09 | −116.1 |
| **Total (2024–2026)** | **773** | **1,488** | **+901.2** | **1.90** | **+477.5** | **1.01** | **+157.2** |

![EUR/USD Sleeve A annual P&L 2016–2026](results/charts/yearly_performance_2016_2026.png)

### 4.3 Leg-by-leg holdout check and Leg 3 disclosure

| Component | Validation Status | Trades | Mid P&L (pips) | Bid/Ask P&L (pips) | Bid/Ask Sharpe |
|---|---|---:|---:|---:|---:|
| Leg 1 (Filtered session flow) | Pre-registered holdout | 328 | +353.2 | +266.7 | 0.92 |
| Leg 2 (Short-horizon follow-on) | Pre-registered holdout | 773 | +501.1 | +265.7 | 1.02 |
| Leg 3 (Benchmark fixing flow, original one-way) | Pre-registered holdout | 387 | +46.9 | **−54.9** | **−0.19** |
| *Leg 3 (Benchmark fixing flow, two-way diagnostic)* | *Post-holdout change (no clean holdout)* | *772* | *+356.6* | *+152.9* | *0.36* |

**Disclosure on Leg 3:** The pre-registered one-way version of Leg 3 lost money after bid/ask spreads in the 2024–2026 holdout (−54.9 pips). A post-holdout diagnostic showed that trading the fixing-flow leg symmetrically (two-way) stayed positive across 2024–2026 (+152.9 pips bid/ask), and the demo bot was updated accordingly. Because that change was made *after* seeing the holdout, **the two-way Leg 3 has no clean out-of-sample test** and is treated as unvalidated until forward testing builds its own sample.

### 4.4 Monte Carlo drawdown bands vs holdout

In-sample 3-year block-bootstrap drawdown bands (10,000 paths, 5-day blocks) framed realistic expectations prior to unsealing 2024–2026. Actual holdout drawdowns (108.0 pips mid; 145.0 pips bid/ask) landed well inside the 95th-percentile bands (181.4 pips mid; 215.0 pips bid/ask), while the 0.5-pip stress drawdown (254.5 pips) sat right at its simulated 95th percentile (257.2 pips).

![3-year Monte Carlo drawdown bands vs sealed holdout](results/charts/monte_carlo_drawdown_profile.png)

### 4.5 Cross-pair replication (2016–2023)

To test whether the intraday flows were a EUR/USD statistical fluke or broad USD institutional order flow, the exact same Sleeve A structure was replicated on **GBP/USD** and **USD/JPY** (USD-aligned) over 2016–2023 (`results/cross_pair_2016_2023.csv`):

| Pair | Median Spread | Mid Total (pips) | Mid Sharpe | Mid Positive Years | Bid/Ask Total (pips) | Bid/Ask Sharpe | Bid/Ask Positive Years |
|---|---:|---:|---:|---:|---:|---:|---:|
| **EUR/USD** | 0.3 pips | +5,166.8 | 3.26 | 8 / 8 | +4,094.9 | 2.58 | 8 / 8 |
| **GBP/USD** | 0.8 pips | +3,965.7 | 1.68 | 8 / 8 | +630.8 | 0.27 | 4 / 8 |
| **USD/JPY** *(USD-aligned)* | 0.3 pips | +2,263.1 | 1.38 | 8 / 8 | +842.3 | 0.51 | 5 / 8 |

All three majors were positive on mid-prices in **all 8 of 8 years**, supporting the institutional-flow hypothesis. However, **only EUR/USD cleanly survived actual bid/ask spreads**, reinforcing that execution costs dominate short-horizon FX edges.

![Cost sensitivity and cross-pair replication](results/charts/cost_sensitivity_and_crosscheck.png)

### 4.6 Stop-loss and tail-risk study

A sweep across tight fixed stops and recent-range stops on 2016–2023 showed that **tight stops consistently hurt performance**: the tightest fixed stop triggered on over 40% of trades and cut Sleeve A bid/ask Sharpe from 2.58 to 1.59 (and total pips by more than half), because normal intraday noise stopped out trades that otherwise finished profitably at the horizon exit. Instead, the strategy uses a **wide broker-side disaster stop** purely to cap extreme macro-shock tail risk; it triggers on well under 1% of trades (0.54% in the 2024–2026 holdout) while preserving nearly all of the unstopped Sharpe.

## 5. What failed

Documenting negative results is essential to avoiding selection bias. Several intuitive hypotheses tested on 2016–2023 did **not** survive scrutiny:

- **Naive Asian-range breakouts and quick reclaims:** While London liquidity steps up sharply at the European open, entering the first breakout of the Asian range produced nearly symmetric favourable and adverse excursions over 2 hours (median ~10.5 vs 10.8 pips) and no standalone directional edge.
- **Overnight Asian-session drift:** Mean open-to-close return across 2,075 weekdays was +0.48 pips (50.9% positive, *t* = 1.21) — indistinguishable from noise.
- **Round-figure and range-compression filters:** Conditioning Asian ranges on psychological round levels or volatility compression did not produce a durable standalone edge after spreads.
- **Cross-pair execution on GBP/USD and USD/JPY:** Mid-price flows replicated, but real bid/ask spreads eroded Sharpe to 0.27 (GBP/USD) and 0.51 (USD/JPY).
- **One-way Leg 3 in holdout:** Lost −54.9 pips on actual bid/ask during 2024–2026.

## 6. Limitations and current status

- **Not real money:** All results above are historical backtests. Automated demo forward testing began on **28 December 2026**; live capital will not be committed until demo execution matches backtest assumptions over a meaningful sample.
- **In-sample selection decay:** Out-of-sample bid/ask Sharpe dropped from 2.47 (2016–2023) to 1.01 (2024–2026). That compression is normal when moving from research to unseen data, and future performance could decay further.
- **Execution-cost sensitivity:** Under a 0.5-pip-per-trade stress test, holdout Sharpe falls to 0.33, and 2026 was slightly negative (−11.5 pips) even on actual Dukascopy spreads. Edge viability depends tightly on low spreads and clean fills.
- **Post-holdout modification:** Switching Leg 3 to two-way happened after unsealing 2024–2026, so that leg has no clean out-of-sample validation yet.
- **AI-assisted workflow:** This research was built with AI agents under my direction. I set the research questions, leakage firewall, statistical criteria, and go/no-go decisions while using AI agents to implement data pipelines, simulations, and verification scripts.

## 7. Repository structure & quickstart

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── toolkit/
│   ├── __init__.py
│   ├── metrics.py          # Daily Sharpe, Sortino, drawdown, underwater, yearly summary
│   ├── permutation.py      # Sign-flip & random-shift permutation (luck) tests
│   ├── monte_carlo.py      # Circular block-bootstrap drawdown & return simulator
│   ├── holdout.py          # Sealed-holdout harness with pre-registered pass/fail gates
│   └── costs.py            # Cost-sensitivity sweep & Deflated Sharpe Ratio helper
├── examples/
│   └── demo_public_strategy.py  # Runnable demo on synthetic data + public MA crossover
└── results/
    ├── in_sample_2016_2023_summary.csv
    ├── holdout_2024_2026_gates.csv
    ├── holdout_2024_2026_by_year.csv
    ├── holdout_2024_2026_by_leg.csv
    ├── cross_pair_2016_2023.csv
    └── charts/
        ├── equity_curve_2016_2026.png
        ├── yearly_performance_2016_2026.png
        ├── cost_sensitivity_and_crosscheck.png
        └── monte_carlo_drawdown_profile.png
```

### Running the validation toolkit demo

The example script requires no private data. It generates synthetic FX-like data and runs a simple **public placeholder strategy** (a 10/40 moving-average crossover) through every check in `toolkit/`:

```bash
pip install -r requirements.txt
python examples/demo_public_strategy.py
```

On synthetic noise, the harness honestly rejects the placeholder strategy (high permutation *p*-values, low Deflated Sharpe Ratio, and a `FAIL` holdout verdict) — illustrating how the checks filter out spurious patterns.

## Author

Daniil Pellizzoni — BSc Business Management, Bayes Business School, City St George's, University of London.  
GitHub: [DP-code6](https://github.com/DP-code6)
