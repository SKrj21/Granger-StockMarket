"""
Granger Causality Figure — Generic Two-Series Analysis
=======================================================
Requirements:
    pip install pandas numpy matplotlib statsmodels

Input CSV format (Investing.com weekly export):
    Columns: Date, Price, Open, High, Low, Vol., Change %
    Date format: DD/MM/YYYY  (e.g. 17/05/2026)
    Price: numeric, may contain commas (e.g. "1,234.56")

Usage:
    python granger_causality_figure.py --s1 <file> --s2 <file> [options]

Examples:
    # WTI Oil vs XLE Energy ETF
    python granger_causality_figure.py \\
        --s1 WTI.csv --label1 "WTI Oil" \\
        --s2 XLE.csv --label2 "XLE ETF"

    # Apple vs Nasdaq
    python granger_causality_figure.py \\
        --s1 AAPL.csv --label1 "Apple (AAPL)" \\
        --s2 QQQ.csv  --label2 "Nasdaq (QQQ)"

    # Gold vs S&P 500 with custom date range and output
    python granger_causality_figure.py \\
        --s1 GOLD.csv --label1 "Gold" \\
        --s2 SPY.csv  --label2 "S&P 500" \\
        --start 2018-01-01 --end 2024-12-31 \\
        --lags 8 --out gold_vs_sp500.png

    # Add custom event markers (date:label, date:label, ...)
    python granger_causality_figure.py \\
        --s1 WTI.csv  --label1 "WTI Oil" \\
        --s2 XLE.csv  --label2 "XLE ETF" \\
        --events "2014-11:OPEC war,2020-04:COVID-19,2022-03:Russia-Ukraine"
"""

import argparse
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from statsmodels.tsa.stattools import grangercausalitytests, adfuller
import warnings
warnings.filterwarnings('ignore')


# ── Argument parser ────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Granger causality analysis and figure for any two weekly price series.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    # Required: the two CSV files
    parser.add_argument("--s1", required=True, metavar="FILE",
        help="Path to the first series CSV file (the potential cause, X)")
    parser.add_argument("--s2", required=True, metavar="FILE",
        help="Path to the second series CSV file (the potential effect, Y)")

    # Optional: display labels
    parser.add_argument("--label1", default=None, metavar="TEXT",
        help="Display label for series 1 (default: filename without extension)")
    parser.add_argument("--label2", default=None, metavar="TEXT",
        help="Display label for series 2 (default: filename without extension)")

    # Optional: units shown on y-axes
    parser.add_argument("--unit1", default="USD", metavar="TEXT",
        help="Y-axis unit label for series 1 (default: USD)")
    parser.add_argument("--unit2", default="USD", metavar="TEXT",
        help="Y-axis unit label for series 2 (default: USD)")

    # Optional: analysis settings
    parser.add_argument("--start", default=None, metavar="YYYY-MM-DD",
        help="Start date for the analysis (default: earliest common date)")
    parser.add_argument("--end", default=None, metavar="YYYY-MM-DD",
        help="End date for the analysis (default: latest common date)")
    parser.add_argument("--lags", type=int, default=5, metavar="N",
        help="Maximum number of lags for the Granger test (default: 5)")
    parser.add_argument("--rolling", type=int, default=26, metavar="N",
        help="Rolling window size for correlation in Panel B (default: 26 weeks)")

    # Optional: event markers
    parser.add_argument("--events", default=None, metavar="TEXT",
        help=("Comma-separated list of events to mark on the price chart.\n"
              "Format: YYYY-MM:Label,YYYY-MM:Label,...\n"
              "Example: \"2020-04:COVID-19,2022-03:Russia-Ukraine\""))

    # Optional: output
    parser.add_argument("--out", default="granger_causality.png", metavar="FILE",
        help="Output PNG filename (default: granger_causality.png)")
    parser.add_argument("--dpi", type=int, default=180, metavar="N",
        help="Figure resolution in DPI (default: 180)")

    return parser.parse_args()


# ── Helpers ────────────────────────────────────────────────────────────────
def default_label(path):
    """Derive a display label from a file path if none is provided."""
    import os
    return os.path.splitext(os.path.basename(path))[0]


def load_investing(path):
    """Load an Investing.com weekly CSV export → clean Date/Price DataFrame."""
    try:
        df = pd.read_csv(path, thousands=',')
    except FileNotFoundError:
        print(f"\nERROR: File not found — {path}")
        sys.exit(1)
    df.columns = df.columns.str.strip().str.replace('\ufeff', '')
    if 'Date' not in df.columns or 'Price' not in df.columns:
        print(f"\nERROR: '{path}' must have 'Date' and 'Price' columns.")
        print(f"       Columns found: {list(df.columns)}")
        sys.exit(1)
    try:
        df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
    except ValueError:
        # Some Investing.com exports (e.g. daily US-market series) use
        # MM/DD/YYYY rather than the documented DD/MM/YYYY.
        df['Date'] = pd.to_datetime(df['Date'], dayfirst=False)
    df = df.sort_values('Date').reset_index(drop=True)
    df['Price'] = df['Price'].astype(str).str.replace(',', '').astype(float)
    return df[['Date', 'Price']]


def parse_events(events_str):
    """Parse --events string into a list of (datetime, label) tuples."""
    events = []
    if not events_str:
        return events
    for item in events_str.split(','):
        item = item.strip()
        if ':' not in item:
            print(f"WARNING: Skipping malformed event '{item}' — expected YYYY-MM:Label")
            continue
        date_part, label = item.split(':', 1)
        try:
            events.append((pd.to_datetime(date_part.strip()), label.strip()))
        except Exception:
            print(f"WARNING: Could not parse event date '{date_part}' — skipping.")
    return events


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # Resolve display labels
    label1 = args.label1 or default_label(args.s1)
    label2 = args.label2 or default_label(args.s2)

    # Load data
    print(f"\nLoading Series 1 ({label1}) from : {args.s1}")
    print(f"Loading Series 2 ({label2}) from : {args.s2}")
    s1 = load_investing(args.s1)
    s2 = load_investing(args.s2)

    # Merge on common dates
    merged = pd.merge(s1, s2, on='Date', suffixes=('_s1', '_s2'))

    # Apply date range
    start = args.start or str(merged['Date'].min().date())
    end   = args.end   or str(merged['Date'].max().date())
    merged = merged[(merged['Date'] >= start) & (merged['Date'] <= end)]
    merged = merged.sort_values('Date').reset_index(drop=True)

    if len(merged) < 30:
        print(f"\nERROR: Only {len(merged)} overlapping rows found between {start} and {end}.")
        print("       Check that both files cover the same date range.")
        sys.exit(1)

    print(f"Merged rows : {len(merged)}  |  "
          f"{merged['Date'].iloc[0].date()} → {merged['Date'].iloc[-1].date()}")

    # Weekly log-returns
    merged['ret_s1'] = np.log(merged['Price_s1'] / merged['Price_s1'].shift(1))
    merged['ret_s2'] = np.log(merged['Price_s2'] / merged['Price_s2'].shift(1))
    merged = merged.dropna().reset_index(drop=True)

    # ADF stationarity tests
    adf_s1 = adfuller(merged['ret_s1'])
    adf_s2 = adfuller(merged['ret_s2'])
    print(f"ADF {label1} returns : stat={adf_s1[0]:.3f},  p={adf_s1[1]:.4f}")
    print(f"ADF {label2} returns : stat={adf_s2[0]:.3f},  p={adf_s2[1]:.4f}")
    if adf_s1[1] > 0.05:
        print(f"  WARNING: {label1} returns may not be stationary (p={adf_s1[1]:.4f} > 0.05)")
    if adf_s2[1] > 0.05:
        print(f"  WARNING: {label2} returns may not be stationary (p={adf_s2[1]:.4f} > 0.05)")

    # Granger causality tests
    # S1 → S2: does knowing past S1 help predict S2?
    data_s1_to_s2 = merged[['ret_s2', 'ret_s1']].values
    # S2 → S1: does knowing past S2 help predict S1?
    data_s2_to_s1 = merged[['ret_s1', 'ret_s2']].values

    gc_s1_s2 = grangercausalitytests(data_s1_to_s2, maxlag=args.lags, verbose=False)
    gc_s2_s1 = grangercausalitytests(data_s2_to_s1, maxlag=args.lags, verbose=False)

    p_s1_s2 = [gc_s1_s2[lag][0]['ssr_ftest'][1] for lag in range(1, args.lags + 1)]
    p_s2_s1 = [gc_s2_s1[lag][0]['ssr_ftest'][1] for lag in range(1, args.lags + 1)]

    print(f"Granger p-values ({label1} → {label2}) : {[round(p, 4) for p in p_s1_s2]}")
    print(f"Granger p-values ({label2} → {label1}) : {[round(p, 4) for p in p_s2_s1]}")

    # Rolling correlation
    merged['roll_corr'] = merged['ret_s1'].rolling(args.rolling).corr(merged['ret_s2'])

    # Parse event markers
    events = parse_events(args.events)

    # ── Figure ────────────────────────────────────────────────────────────
    BLUE   = '#1f4e79'
    ORANGE = '#c55a11'
    GREEN  = '#375623'
    RED    = '#c00000'
    LGRAY  = '#f5f5f5'

    date_range = (f"{merged['Date'].iloc[0].strftime('%b %Y')}–"
                  f"{merged['Date'].iloc[-1].strftime('%b %Y')}")

    fig = plt.figure(figsize=(13, 10.5), facecolor='white')
    fig.suptitle(
        f"Granger Causality Analysis: {label1} vs. {label2}  ({date_range})\n"
        f"Source: Investing.com  |  Methodology: Granger (1969); Lütkepohl (2005)",
        fontsize=11, fontweight='bold', y=0.985, va='top', color='#1a1a2e'
    )

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.48, wspace=0.38,
                           top=0.92, bottom=0.09, left=0.08, right=0.97)

    # ── Panel A: Price levels ──────────────────────────────────────────────
    ax1  = fig.add_subplot(gs[0, 0])
    ax1b = ax1.twinx()
    ax1.fill_between(merged['Date'], merged['Price_s1'], alpha=0.15, color=BLUE)
    l1, = ax1.plot(merged['Date'],  merged['Price_s1'], color=BLUE,   lw=1.5,
                   label=f'{label1} ({args.unit1})')
    l2, = ax1b.plot(merged['Date'], merged['Price_s2'], color=ORANGE, lw=1.5,
                    linestyle='--', label=f'{label2} ({args.unit2})')

    # Event markers
    price_min = merged['Price_s1'].min()
    price_max = merged['Price_s1'].max()
    price_range = price_max - price_min
    for i, (xpos, label) in enumerate(events):
        if pd.to_datetime(start) <= xpos <= pd.to_datetime(end):
            ax1.axvline(xpos, color='grey', lw=0.8, linestyle=':', alpha=0.7)
            y_pos = price_min + price_range * (0.25 + (i % 3) * 0.25)
            ax1.text(xpos, y_pos, label, fontsize=6.5, color='#444', ha='center',
                     bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                               alpha=0.7, edgecolor='grey'))

    ax1.set_title('(A)  Price Levels', fontweight='bold', fontsize=9.5, color='#1a1a2e')
    ax1.set_xlabel('Date', fontsize=8.5)
    ax1.set_ylabel(f'{label1} ({args.unit1})', fontsize=8.5, color=BLUE)
    ax1b.set_ylabel(f'{label2} ({args.unit2})', fontsize=8.5, color=ORANGE)
    ax1.tick_params(axis='y', labelcolor=BLUE,   labelsize=7.5)
    ax1b.tick_params(axis='y', labelcolor=ORANGE, labelsize=7.5)
    ax1.tick_params(axis='x', labelsize=7.5, rotation=15)
    ax1.legend([l1, l2], [l1.get_label(), l2.get_label()], fontsize=7.5, loc='upper right')
    ax1.set_facecolor(LGRAY)

    # ── Panel B: Weekly log-returns + rolling correlation ──────────────────
    ax2  = fig.add_subplot(gs[0, 1])
    ax2b = ax2.twinx()
    ax2.plot(merged['Date'], merged['ret_s1'] * 100, color=BLUE,   lw=0.8,
             alpha=0.85, label=f'{label1} Return (%)')
    ax2.plot(merged['Date'], merged['ret_s2'] * 100, color=ORANGE, lw=0.8,
             alpha=0.80, linestyle='--', label=f'{label2} Return (%)')
    ax2.axhline(0, color='grey', lw=0.7, linestyle=':')
    ax2b.plot(merged['Date'], merged['roll_corr'], color=GREEN, lw=1.3, alpha=0.7)
    ax2b.axhline(0.5, color=GREEN, lw=0.7, linestyle=':', alpha=0.5)
    ax2b.set_ylabel(f'{args.rolling}-week Rolling Corr.', fontsize=8, color=GREEN)
    ax2b.tick_params(axis='y', labelcolor=GREEN, labelsize=7.5)
    ax2b.set_ylim(-0.3, 1.3)
    ax2.set_title(f'(B)  Weekly Log-Returns & {args.rolling}-week Rolling Correlation',
                  fontweight='bold', fontsize=9.5, color='#1a1a2e')
    ax2.set_xlabel('Date', fontsize=8.5)
    ax2.set_ylabel('Log-Return (%)', fontsize=8.5)
    ax2.tick_params(labelsize=7.5, axis='x', rotation=15)
    ax2.tick_params(labelsize=7.5, axis='y')
    ax2.legend([plt.Line2D([0],[0], color=BLUE,   lw=1.5),
                plt.Line2D([0],[0], color=ORANGE, lw=1.5, linestyle='--'),
                plt.Line2D([0],[0], color=GREEN,  lw=1.5)],
               [f'{label1} Return (%)', f'{label2} Return (%)',
                f'{args.rolling}-week rolling corr.'],
               fontsize=7, loc='lower right')
    ax2.set_facecolor(LGRAY)

    # ── Panel C: Granger p-values bar chart ───────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    lags_list = list(range(1, args.lags + 1))
    x, w = np.arange(len(lags_list)), 0.32
    b1 = ax3.bar(x - w/2, p_s1_s2, w, color=BLUE,
                 label=f'{label1} → {label2}', zorder=3)
    b2 = ax3.bar(x + w/2, p_s2_s1, w, color=ORANGE,
                 label=f'{label2} → {label1}', zorder=3)

    for bar in b1:
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=7, color=BLUE)
    for bar in b2:
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=7, color=ORANGE)

    ax3.axhline(0.05, color=RED, lw=1.8, linestyle='--',
                label='α = 0.05 significance threshold', zorder=4)
    ax3.set_title('(C)  Granger Causality F-test — p-values by Lag',
                  fontweight='bold', fontsize=9.5, color='#1a1a2e')
    ax3.set_xlabel('Lag (weeks)', fontsize=8.5)
    ax3.set_ylabel('p-value', fontsize=8.5)
    ax3.set_xticks(x)
    ax3.set_xticklabels([f'Lag {l}' for l in lags_list], fontsize=8)
    ax3.tick_params(axis='y', labelsize=8)
    ax3.set_ylim(0, min(max(max(p_s1_s2), max(p_s2_s1)) * 1.4, 1.0))
    ax3.yaxis.grid(True, linestyle=':', alpha=0.6)
    ax3.set_facecolor(LGRAY)
    ax3.legend(fontsize=7.5, loc='upper right')

    def sig_label(p_vals, a, b):
        sig_lags = [i+1 for i, p in enumerate(p_vals) if p < 0.05]
        if not sig_lags:
            return f"{a}→{b}: not significant"
        return f"{a}→{b}: sig. at lag(s) {sig_lags}"

    ax3.text(0.02, 0.96, sig_label(p_s1_s2, label1, label2),
             transform=ax3.transAxes, fontsize=7.5, color=BLUE, va='top',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=BLUE, alpha=0.85))
    ax3.text(0.02, 0.80, sig_label(p_s2_s1, label2, label1),
             transform=ax3.transAxes, fontsize=7.5, color=ORANGE, va='top',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=ORANGE, alpha=0.85))

    # ── Panel D: Return scatter + OLS ─────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.scatter(merged['ret_s1'] * 100, merged['ret_s2'] * 100,
                alpha=0.35, s=12, color=BLUE, edgecolors='none')
    m, b_int = np.polyfit(merged['ret_s1'], merged['ret_s2'], 1)
    xfit = np.linspace(merged['ret_s1'].min(), merged['ret_s1'].max(), 200)
    ax4.plot(xfit * 100, (m * xfit + b_int) * 100, color=RED, lw=2,
             label=f'OLS fit  (β = {m:.2f})')
    ax4.axhline(0, color='grey', lw=0.6, linestyle=':')
    ax4.axvline(0, color='grey', lw=0.6, linestyle=':')
    corr = merged['ret_s1'].corr(merged['ret_s2'])
    ax4.text(0.05, 0.93, f'Pearson r = {corr:.3f}', transform=ax4.transAxes,
             fontsize=8.5, color='#1a1a2e',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='grey', alpha=0.85))
    ax4.text(0.05, 0.80, f'β (slope) = {m:.3f}', transform=ax4.transAxes,
             fontsize=8.5, color=RED,
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=RED, alpha=0.85))
    ax4.set_title(f'(D)  {label1} vs. {label2} Weekly Returns — Scatter',
                  fontweight='bold', fontsize=9.5, color='#1a1a2e')
    ax4.set_xlabel(f'{label1} Weekly Log-Return (%)', fontsize=8.5)
    ax4.set_ylabel(f'{label2} Weekly Log-Return (%)', fontsize=8.5)
    ax4.tick_params(labelsize=8)
    ax4.legend(fontsize=8, loc='lower right')
    ax4.set_facecolor(LGRAY)

    # ── Footer ────────────────────────────────────────────────────────────
    fig.text(0.5, 0.01,
             f"ADF stationarity — {label1}: p={adf_s1[1]:.4f}, {label2}: p={adf_s2[1]:.4f}. "
             f"Granger F-test (ssr_ftest). Weekly data, {date_range} ({len(merged)} obs). "
             f"Source: Investing.com.",
             ha='center', fontsize=7.5, style='italic', color='#444444')

    plt.savefig(args.out, dpi=args.dpi, bbox_inches='tight',
                facecolor='white', edgecolor='none')

    print(f"\nFigure saved → {args.out}")
    print(f"Summary:")
    print(f"  Series 1     : {label1}")
    print(f"  Series 2     : {label2}")
    print(f"  Observations : {len(merged)}")
    print(f"  Period       : {merged['Date'].iloc[0].date()} to {merged['Date'].iloc[-1].date()}")
    print(f"  ADF {label1} p : {adf_s1[1]:.4f}")
    print(f"  ADF {label2} p : {adf_s2[1]:.4f}")
    print(f"  {label1}→{label2} p : {[round(p, 4) for p in p_s1_s2]}")
    print(f"  {label2}→{label1} p : {[round(p, 4) for p in p_s2_s1]}")


if __name__ == "__main__":
    main()
