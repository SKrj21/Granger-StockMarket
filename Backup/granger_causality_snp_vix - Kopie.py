"""
granger_causality_snp_vix.py
Granger Causality Analysis: S&P 500 Returns vs VIX Changes
Based on Shah (2024) - International Journal of Social Science and Economic Research
Usage: python granger_causality_snp_vix.py [--snp PATH] [--vix PATH] [--maxlag N] [--out DIR]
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
def load_series(path, name):
    df = pd.read_csv(path, thousands=",", encoding="utf-8-sig")
    df.columns = [c.strip().strip('"') for c in df.columns]
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    df = df.sort_values("Date").set_index("Date")
    df[name] = pd.to_numeric(df["Price"].astype(str).str.replace(",", ""), errors="coerce")
    return df[[name]].dropna()

def adf_summary(series, name):
    res = adfuller(series.dropna(), autolag="AIC")
    return f"ADF {name}: stat={res[0]:.3f}, p={res[1]:.4f}"


# ── Main ──────────────────────────────────────────────────────────────────────
def main(snp_path, vix_path, maxlag, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load
    snp = load_series(snp_path, "SP500")
    vix = load_series(vix_path, "VIX")
    df  = snp.join(vix, how="inner").dropna()

    # 2. Returns / log-changes
    df["SP500_ret"] = np.log(df["SP500"]).diff() * 100
    df["VIX_chg"]   = np.log(df["VIX"]).diff()   * 100
    df = df.dropna()

    print(adf_summary(df["SP500_ret"], "SP500 log-ret"))
    print(adf_summary(df["VIX_chg"],   "VIX log-chg"))

    # 3. Granger tests (both directions)
    gc_vix_to_sp = grangercausalitytests(df[["SP500_ret","VIX_chg"]],  maxlag=maxlag, verbose=False)
    gc_sp_to_vix = grangercausalitytests(df[["VIX_chg","SP500_ret"]], maxlag=maxlag, verbose=False)

    lags   = range(1, maxlag+1)
    p_v2s  = [gc_vix_to_sp[k][0]["ssr_ftest"][1] for k in lags]
    p_s2v  = [gc_sp_to_vix[k][0]["ssr_ftest"][1] for k in lags]
    F_v2s  = [gc_vix_to_sp[k][0]["ssr_ftest"][0] for k in lags]
    F_s2v  = [gc_sp_to_vix[k][0]["ssr_ftest"][0] for k in lags]

    # ─────────────────────────────────────────────────────────────────────────
    # FIGURE 1 – Price levels + rolling correlation
    # ─────────────────────────────────────────────────────────────────────────
    fig1, axes = plt.subplots(3, 1, figsize=(10, 8),
                              gridspec_kw={"height_ratios": [2, 2, 1.2]})
    fig1.suptitle("Figure 1 – S&P 500 and VIX: Price Levels and Rolling Correlation",
                  fontsize=12, fontweight="bold", y=0.98)

    ax1, ax2, ax3 = axes

    ax1.plot(df.index, df["SP500"], color=BLUE, linewidth=0.9, label="S&P 500")
    ax1.set_ylabel("S&P 500 Index", color=BLUE)
    ax1.tick_params(axis="y", labelcolor=BLUE)
    ax1.set_title("S&P 500 Daily Close Price", fontsize=10)

    ax2.plot(df.index, df["VIX"], color=RED, linewidth=0.9, label="VIX")
    ax2.set_ylabel("VIX Level", color=RED)
    ax2.tick_params(axis="y", labelcolor=RED)
    ax2.set_title("CBOE VIX Daily Close", fontsize=10)

    roll_corr = df["SP500_ret"].rolling(60).corr(df["VIX_chg"])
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

    a1.plot(df.index, df["SP500_ret"], color=BLUE, linewidth=0.5, alpha=0.85)
    a1.set_ylabel("S&P 500 log-ret (%)", fontsize=9)
    a1.axhline(0, color="black", linewidth=0.5)

    a2.plot(df.index, df["VIX_chg"], color=RED, linewidth=0.5, alpha=0.85)
    a2.set_ylabel("VIX log-change (%)", fontsize=9)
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

    ax_f, ax_p = axes3
    ax_f.plot(lags_list, F_v2s, "o-", color=RED,  label="VIX → S&P 500", linewidth=1.6, markersize=5)
    ax_f.plot(lags_list, F_s2v, "s--", color=BLUE, label="S&P 500 → VIX", linewidth=1.6, markersize=5)
    ax_f.set_xlabel("Lag (days)")
    ax_f.set_ylabel("F-statistic")
    ax_f.set_title("F-Statistics (higher = stronger predictive power)")
    ax_f.legend(fontsize=9)
    ax_f.set_xticks(lags_list)

    ax_p.plot(lags_list, p_v2s, "o-", color=RED,  label="VIX → S&P 500", linewidth=1.6, markersize=5)
    ax_p.plot(lags_list, p_s2v, "s--", color=BLUE, label="S&P 500 → VIX", linewidth=1.6, markersize=5)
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
    model = VAR(df[["SP500_ret","VIX_chg"]])
    best_lag = max(1, int(np.argmin([model.fit(k).aic for k in range(1, maxlag+1)]) + 1))
    res = model.fit(best_lag)
    irf = res.irf(10)

    fig4, axes4 = plt.subplots(1, 2, figsize=(11, 4.5))
    fig4.suptitle("Figure 4 – Scatter Relationship and Impulse Response Function\n"
                  f"(VAR({best_lag}) – optimal lag by AIC)",
                  fontsize=12, fontweight="bold")

    ax_sc, ax_ir = axes4

    # Scatter
    ax_sc.scatter(df["SP500_ret"], df["VIX_chg"],
                  alpha=0.18, s=6, color="steelblue", edgecolors="none")
    m, b = np.polyfit(df["SP500_ret"], df["VIX_chg"], 1)
    xs = np.linspace(df["SP500_ret"].min(), df["SP500_ret"].max(), 200)
    ax_sc.plot(xs, m*xs + b, color=RED, linewidth=1.4, label=f"OLS slope={m:.2f}")
    ax_sc.set_xlabel("S&P 500 log-return (%)")
    ax_sc.set_ylabel("VIX log-change (%)")
    ax_sc.set_title("Contemporaneous Relationship")
    ax_sc.legend(fontsize=9)

    # IRF: shock to SP500 → VIX
    horizons = np.arange(11)
    irf_s2v = irf.irfs[:, 1, 0]   # response of VIX to SP500 shock
    irf_v2s = irf.irfs[:, 0, 1]   # response of SP500 to VIX shock
    ax_ir.plot(horizons, irf_s2v, "o-", color=BLUE, label="S&P 500 shock → VIX",  linewidth=1.6, markersize=5)
    ax_ir.plot(horizons, irf_v2s, "s--",color=RED,  label="VIX shock → S&P 500", linewidth=1.6, markersize=5)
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
    print(f"  VIX -> S&P 500: F={F_v2s[0]:.3f}, p={p_v2s[0]:.4f}")
    print(f"  S&P 500 -> VIX: F={F_s2v[0]:.3f}, p={p_s2v[0]:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Granger causality: S&P 500 vs VIX")
    parser.add_argument("--snp",    default="SnP_500_Historical2014Daily.csv")
    parser.add_argument("--vix",    default="CBOE_VIX_Historical2014Daily.csv")
    parser.add_argument("--maxlag", type=int, default=5)
    parser.add_argument("--out",    default="figures")
    args = parser.parse_args()
    main(args.snp, args.vix, args.maxlag, args.out)
