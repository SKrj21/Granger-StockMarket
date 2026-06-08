# Granger-StockMarket

Generic Granger causality and VAR/impulse-response analysis for any two daily price series
(e.g. an equity index vs. a volatility gauge, a stock vs. its sector ETF, a commodity vs. a
related instrument).

## Background

[Granger causality](https://en.wikipedia.org/wiki/Granger_causality) (Granger, 1969) is a
statistical notion of causality for time series: a series **X is said to "Granger-cause" Y**
if past values of X contain information that helps predict Y *beyond* what is already
contained in past values of Y itself. It is tested by comparing a restricted autoregression
of Y on its own lags against an unrestricted autoregression that also includes lagged values
of X, and checking whether the added lags of X are jointly significant (an F-test on the
sum-of-squared-residuals, `ssr_ftest`).

Two practical requirements drive the methodology used here (see Lütkepohl, 2005):

- **Stationarity** — Granger tests assume stationary inputs, so raw price levels are
  converted to daily log-returns (`log(P_t / P_{t-1})`) and checked with an Augmented
  Dickey-Fuller (ADF) test before the causality test is run.
- **Lag selection** — causality can appear or disappear depending on how many lags are
  included, so the script reports results across a *range* of lags, and additionally fits a
  VAR model whose lag order is chosen by AIC to study impulse responses.

This script grew out of the worked Granger-causality examples in
[`04_GrangerCausality.ipynb`](04_GrangerCausality.ipynb) (Chapter 4 notes by Carlo Vincienzo
G. Dajac) and an applied study of the relationship between the **S&P 500** and the
**CBOE VIX** ("fear index") based on Shah (2024, *International Journal of Social Science
and Economic Research*) — a classic example of a strong, well-documented
volatility ⇄ equity-return feedback loop. It has since been generalized so the same
analysis can be pointed at *any* two daily price series via `--s1`/`--s2`.

## Requirements

```
pip install pandas numpy matplotlib statsmodels
```

## Input data format

The script expects daily CSV exports from [Investing.com](https://www.investing.com/) with
the following columns:

| Column | Description |
|---|---|
| `Date` | Date as `DD/MM/YYYY` or `MM/DD/YYYY` (both are auto-detected; e.g. `17/05/2026` or `05/29/2026`) |
| `Price` | Closing price, numeric (commas allowed, e.g. `"1,234.56"`) |
| `Open`, `High`, `Low`, `Vol.`, `Change %` | Present in the export but not used |

Only `Date` and `Price` are required.

## Usage

```
python granger_causality_snp_vix.py --s1 <file> --s2 <file> [--label1 TEXT] [--label2 TEXT] [--maxlag N] [--out DIR]
```

### Example

S&P 500 vs. VIX with a 5-day max lag, figures written to `figures/`:
```
python granger_causality_snp_vix.py \
    --s1 SnP_500_Historical2014Daily.csv --label1 "S&P 500" \
    --s2 CBOE_VIX_Historical2014Daily.csv --label2 "VIX" \
    --maxlag 5 --out figures
```

## Options

| Flag | Default | Description |
|---|---|---|
| `--s1` | *(required)* | Path to the first series CSV |
| `--s2` | *(required)* | Path to the second series CSV |
| `--label1` | filename | Display label / column name for series 1 |
| `--label2` | filename | Display label / column name for series 2 |
| `--maxlag` | `5` | Maximum number of lags for the Granger test and VAR lag-order search |
| `--out` | `figures` | Output directory for the generated PNGs |

## What the script does

1. Loads both CSVs, parses dates (auto-detecting `DD/MM/YYYY` vs. `MM/DD/YYYY`), and joins
   the two series on common dates.
2. Computes daily log-returns for each series and runs an Augmented Dickey-Fuller (ADF)
   stationarity test on each return series, printing the results to the console.
3. Runs bidirectional Granger causality F-tests (`ssr_ftest`) for lags 1…`--maxlag` in both
   directions (S1 → S2 and S2 → S1).
4. Fits a VAR model on the two return series, selecting the optimal lag order by AIC, and
   computes impulse-response functions (10-day horizon).
5. Renders four PNG figures and saves them to `--out`:
   - **Figure 1 — Price Levels & Rolling Correlation**: both series' daily closes plus a
     60-day rolling correlation of their log-returns.
   - **Figure 2 — Stationary Series**: the daily log-return series used as Granger/VAR
     inputs.
   - **Figure 3 — Granger Causality Results by Lag**: F-statistics and p-values for both
     causal directions across lags 1…`--maxlag`, with 5%/1% significance thresholds.
   - **Figure 4 — Scatter & Impulse Response**: a contemporaneous return scatter with OLS
     fit, and impulse-response functions from the fitted VAR model showing how a shock to
     one series propagates into the other over a 10-day horizon.
6. Prints a summary (ADF stationarity stats and a lag-1 Granger summary in both directions)
   to the console.

## Output

Four PNG figures (`fig1_levels_correlation.png`, `fig2_log_returns.png`,
`fig3_granger_results.png`, `fig4_scatter_irf.png`) saved to `--out` (default `figures/`),
plus console output reporting the ADF stationarity tests and Granger-causality results in
both directions.
