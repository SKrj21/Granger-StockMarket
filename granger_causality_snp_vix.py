"""
granger_causality_snp_vix.py
Generic Granger Causality Analysis for any two daily price series
(price levels, log-returns, Granger F-tests, VAR impulse responses).
Based on Shah (2024) - International Journal of Social Science and Economic Research
Usage: python granger_causality_snp_vix.py --s1 PATH --s2 PATH [--label1 TEXT] [--label2 TEXT] [--maxlag N] [--out DIR]
"""

import argparse
import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from statsmodels.tsa.stattools import grangercausalitytests, adfuller
from statsmodels.tsa.api import VAR

# ── Styling ──────────────────────────────────────────────────────────────────
BLUE   = "#2166AC"
RED    = "#D6604D"
GRAY   = "#888888"
LGRAY  = "#F4F4F4"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linewidth": 0.6,
})

# ── Helpers ───────────────────────────────────────────────────────────────────
def default_label(path):
    return os.path.splitext(os.path.basename(path))[0]


def load_series(path, name):
    df = pd.read_csv(path, thousands=",", encoding="utf-8-sig")
    df.columns = [c.strip().strip('"') for c in df.columns]
    try:
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    except ValueError:
        # Some Investing.com exports (e.g. daily US-market series) use
        # MM/DD/YYYY rather than the documented DD/MM/YYYY.
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=False)
    df = df.sort_values("Date").set_index("Date")
    df[name] = pd.to_numeric(df["Price"].astype(str).str.replace(",", ""), errors="coerce")
    return df[[name]].dropna()

def adf_summary(series, name):
    res = adfuller(series.dropna(), autolag="AIC")
    return f"ADF {name}: stat={res[0]:.3f}, p={res[1]:.4f}"


# ── Main ──────────────────────────────────────────────────────────────────────
def main(s1_path, s2_path, label1, label2, maxlag, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    ret1, ret2 = f"{label1}_ret", f"{label2}_ret"

    # 1. Load
    s1 = load_series(s1_path, label1)
    s2 = load_series(s2_path, label2)
    df = s1.join(s2, how="inner").dropna()

    # 2. Returns / log-changes
    df[ret1] = np.log(df[label1]).diff() * 100
    df[ret2] = np.log(df[label2]).diff() * 100
    df = df.dropna()

    print(adf_summary(df[ret1], f"{label1} log-ret"))
    print(adf_summary(df[ret2], f"{label2} log-ret"))

    # 3. Granger tests (both directions)
    gc_2to1 = grangercausalitytests(df[[ret1, ret2]], maxlag=maxlag, verbose=False)
    gc_1to2 = grangercausalitytests(df[[ret2, ret1]], maxlag=maxlag, verbose=False)

    lags   = range(1, maxlag+1)
    p_2to1 = [gc_2to1[k][0]["ssr_ftest"][1] for k in lags]
    p_1to2 = [gc_1to2[k][0]["ssr_ftest"][1] for k in lags]
    F_2to1 = [gc_2to1[k][0]["ssr_ftest"][0] for k in lags]
    F_1to2 = [gc_1to2[k][0]["ssr_ftest"][0] for k in lags]

    # ─────────────────────────────────────────────────────────────────────────
    # FIGURE 1 – Price levels + rolling correlation
    # ─────────────────────────────────────────────────────────────────────────
    fig1, axes = plt.subplots(3, 1, figsize=(10, 8),
                              gridspec_kw={"height_ratios": [2, 2, 1.2]})
    fig1.suptitle(f"Figure 1 – {label1} and {label2}: Price Levels and Rolling Correlation",
                  fontsize=12, fontweight="bold", y=0.98)

    ax1, ax2, ax3 = axes

    ax1.plot(df.index, df[label1], color=BLUE, linewidth=0.9, label=label1)
    ax1.set_ylabel(f"{label1} Level", color=BLUE)
    ax1.tick_params(axis="y", labelcolor=BLUE)
    ax1.set_title(f"{label1} Daily Close Price", fontsize=10)

    ax2.plot(df.index, df[label2], color=RED, linewidth=0.9, label=label2)
    ax2.set_ylabel(f"{label2} Level", color=RED)
    ax2.tick_params(axis="y", labelcolor=RED)
    ax2.set_title(f"{label2} Daily Close", fontsize=10)

    roll_corr = df[ret1].rolling(60).corr(df[ret2])
    ax3.plot(df.index, roll_corr, color="darkorchid", linewidth=0.8)
    ax3.axhline(0, color="black", linewidth=0.6, linestyle="--")
    ax3.set_ylabel("Correlation", fontsize=9)
    ax3.set_title("60-Day Rolling Correlation (log-returns)", fontsize=10)
    ax3.set_ylim(-1.1, 1.1)

    fig1.tight_layout()
    path1 = os.path.join(out_dir, "fig1_levels_correlation.png")
    fig1.savefig(path1, dpi=150, bbox_inches="tight")
    plt.close(fig1)
    print(f"Saved {path1}")

    # ─────────────────────────────────────────────────────────────────────────
    # FIGURE 2 – Log-returns (stationary series)
    # ─────────────────────────────────────────────────────────────────────────
    fig2, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    fig2.suptitle("Figure 2 – Stationary Series Used in Granger Causality Tests\n"
                  "(Daily Log-Returns, %)", fontsize=12, fontweight="bold")

    a1.plot(df.index, df[ret1], color=BLUE, linewidth=0.5, alpha=0.85)
    a1.set_ylabel(f"{label1} log-ret (%)", fontsize=9)
    a1.axhline(0, color="black", linewidth=0.5)

    a2.plot(df.index, df[ret2], color=RED, linewidth=0.5, alpha=0.85)
    a2.set_ylabel(f"{label2} log-change (%)", fontsize=9)
    a2.axhline(0, color="black", linewidth=0.5)

    fig2.tight_layout()
    path2 = os.path.join(out_dir, "fig2_log_returns.png")
    fig2.savefig(path2, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved {path2}")

    # ─────────────────────────────────────────────────────────────────────────
    # FIGURE 3 – Granger F-statistics and p-values by lag
    # ─────────────────────────────────────────────────────────────────────────
    fig3, axes3 = plt.subplots(1, 2, figsize=(11, 4.5))
    fig3.suptitle("Figure 3 – Granger Causality Test Results by Lag\n"
                  "(F-statistic and p-value for both directions)",
                  fontsize=12, fontweight="bold")

    lags_list = list(lags)
    # Plain ASCII arrows: Windows consoles using cp1252 can't print "→".
    label_2to1 = f"{label2} -> {label1}"
    label_1to2 = f"{label1} -> {label2}"

    ax_f, ax_p = axes3
    ax_f.plot(lags_list, F_2to1, "o-", color=RED,  label=label_2to1, linewidth=1.6, markersize=5)
    ax_f.plot(lags_list, F_1to2, "s--", color=BLUE, label=label_1to2, linewidth=1.6, markersize=5)
    ax_f.set_xlabel("Lag (days)")
    ax_f.set_ylabel("F-statistic")
    ax_f.set_title("F-Statistics (higher = stronger predictive power)")
    ax_f.legend(fontsize=9)
    ax_f.set_xticks(lags_list)

    ax_p.plot(lags_list, p_2to1, "o-", color=RED,  label=label_2to1, linewidth=1.6, markersize=5)
    ax_p.plot(lags_list, p_1to2, "s--", color=BLUE, label=label_1to2, linewidth=1.6, markersize=5)
    ax_p.axhline(0.05, color="black", linestyle="--", linewidth=0.8, label="5% threshold")
    ax_p.axhline(0.01, color=GRAY,  linestyle=":",  linewidth=0.8, label="1% threshold")
    ax_p.set_xlabel("Lag (days)")
    ax_p.set_ylabel("p-value")
    ax_p.set_title("p-Values (below 0.05 = Granger-causal)")
    ax_p.legend(fontsize=9)
    ax_p.set_xticks(lags_list)
    ax_p.set_ylim(-0.05, 1.05)

    fig3.tight_layout()
    path3 = os.path.join(out_dir, "fig3_granger_results.png")
    fig3.savefig(path3, dpi=150, bbox_inches="tight")
    plt.close(fig3)
    print(f"Saved {path3}")

    # ─────────────────────────────────────────────────────────────────────────
    # FIGURE 4 – Scatter + VAR impulse response
    # ─────────────────────────────────────────────────────────────────────────
    model = VAR(df[[ret1, ret2]])
    best_lag = max(1, int(np.argmin([model.fit(k).aic for k in range(1, maxlag+1)]) + 1))
    res = model.fit(best_lag)
    irf = res.irf(10)

    fig4, axes4 = plt.subplots(1, 2, figsize=(11, 4.5))
    fig4.suptitle("Figure 4 – Scatter Relationship and Impulse Response Function\n"
                  f"(VAR({best_lag}) – optimal lag by AIC)",
                  fontsize=12, fontweight="bold")

    ax_sc, ax_ir = axes4

    # Scatter
    ax_sc.scatter(df[ret1], df[ret2],
                  alpha=0.18, s=6, color="steelblue", edgecolors="none")
    m, b = np.polyfit(df[ret1], df[ret2], 1)
    xs = np.linspace(df[ret1].min(), df[ret1].max(), 200)
    ax_sc.plot(xs, m*xs + b, color=RED, linewidth=1.4, label=f"OLS slope={m:.2f}")
    ax_sc.set_xlabel(f"{label1} log-return (%)")
    ax_sc.set_ylabel(f"{label2} log-change (%)")
    ax_sc.set_title("Contemporaneous Relationship")
    ax_sc.legend(fontsize=9)

    # IRF: shock to series 1 → series 2 and vice versa
    horizons = np.arange(11)
    irf_1to2 = irf.irfs[:, 1, 0]   # response of series 2 to series-1 shock
    irf_2to1 = irf.irfs[:, 0, 1]   # response of series 1 to series-2 shock
    ax_ir.plot(horizons, irf_1to2, "o-", color=BLUE, label=f"{label1} shock → {label2}",  linewidth=1.6, markersize=5)
    ax_ir.plot(horizons, irf_2to1, "s--",color=RED,  label=f"{label2} shock → {label1}", linewidth=1.6, markersize=5)
    ax_ir.axhline(0, color="black", linewidth=0.6)
    ax_ir.set_xlabel("Horizon (days)")
    ax_ir.set_ylabel("Response")
    ax_ir.set_title("Impulse Response Functions")
    ax_ir.legend(fontsize=9)
    ax_ir.set_xticks(horizons)

    fig4.tight_layout()
    path4 = os.path.join(out_dir, "fig4_scatter_irf.png")
    fig4.savefig(path4, dpi=150, bbox_inches="tight")
    plt.close(fig4)
    print(f"Saved {path4}")

    print("\nAll figures saved to:", out_dir)
    print(f"\nSummary (lag=1):")
    print(f"  {label_2to1}: F={F_2to1[0]:.3f}, p={p_2to1[0]:.4f}")
    print(f"  {label_1to2}: F={F_1to2[0]:.3f}, p={p_1to2[0]:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generic Granger causality + VAR/IRF analysis for any two price series")
    parser.add_argument("--s1", required=True, metavar="FILE",
        help="Path to the first series CSV (Investing.com export with Date/Price columns)")
    parser.add_argument("--s2", required=True, metavar="FILE",
        help="Path to the second series CSV (Investing.com export with Date/Price columns)")
    parser.add_argument("--label1", default=None, metavar="TEXT",
        help="Display label / column name for series 1 (default: filename without extension)")
    parser.add_argument("--label2", default=None, metavar="TEXT",
        help="Display label / column name for series 2 (default: filename without extension)")
    parser.add_argument("--maxlag", type=int, default=5)
    parser.add_argument("--out",    default="figures")
    args = parser.parse_args()

    label1 = args.label1 or default_label(args.s1)
    label2 = args.label2 or default_label(args.s2)

    main(args.s1, args.s2, label1, label2, args.maxlag, args.out)
