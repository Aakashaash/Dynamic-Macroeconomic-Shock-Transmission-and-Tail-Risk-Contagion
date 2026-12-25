# =====================================================================
#  F6 – F12  |  FIXED: no subplots + memory-safe figure sizes
#  Dummy data  |  Times New Roman bold 24pt  |  JPEG 600 DPI
# =====================================================================
import gc
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as sps
from statsmodels.tsa.stattools import adfuller, acf, pacf

plt.rcParams.update({
    "font.family":        "Times New Roman",
    "font.weight":        "bold",
    "axes.titleweight":   "bold",
    "axes.labelweight":   "bold",
    "axes.titlesize":     24,
    "axes.labelsize":     24,
    "xtick.labelsize":    24,
    "ytick.labelsize":    24,
    "legend.fontsize":    24,
    "figure.titlesize":   26,
    "axes.edgecolor":     "#1A1A1A",
    "axes.linewidth":     1.8,
    "xtick.major.width":  1.4,
    "ytick.major.width":  1.4,
})

def bold_ticks(ax, size=24):
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontfamily("Times New Roman")
        lbl.set_fontweight("bold")
        lbl.set_fontsize(size)

def save(fig, fname):
    """Save at 600 DPI JPEG quality 100, then free memory."""
    fig.savefig(fname, dpi=600, format="jpeg",
                pil_kwargs={"quality": 100},
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    gc.collect()
    print(f"  saved -> {fname}")

# ---------------------------------------------------------------------
# DUMMY TRANSFORMED DATA
# ---------------------------------------------------------------------
dates = pd.date_range("2006-01-01", "2026-11-01", freq="MS")
T     = len(dates)
rng   = np.random.default_rng(11)

Y = pd.DataFrame({
    "CPI_infl":   rng.normal(0.20, 0.30, T),
    "FEDFUNDS_d": rng.normal(0.00, 0.20, T),
    "UNRATE_d":   rng.normal(0.00, 0.15, T),
    "INDPRO_g":   rng.normal(0.15, 0.50, T),
    "M2_g":       rng.normal(0.50, 0.40, T),
    "GS10_d":     rng.normal(0.00, 0.15, T),
    "USD_g":      rng.normal(0.00, 0.40, T),
}, index=dates)

for col in Y.columns:
    v = Y[col].values.copy()
    v[1:] += 0.30 * v[:-1]
    Y[col] = v

COLORS = {
    "CPI_infl":   "#1F77B4",
    "FEDFUNDS_d": "#FF7F0E",
    "UNRATE_d":   "#2CA02C",
    "INDPRO_g":   "#D62728",
    "M2_g":       "#9467BD",
    "GS10_d":     "#8C564B",
    "USD_g":      "#E377C2",
}
LETTERS = "abcdefg"

# helper — single-panel line chart (NO subplot)
def line_fig(series, title, color, fname, ylabel="Value",
             xlabel="Date", figsize=(8,6), zero_line=True):
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(series.index, series.values, color=color, linewidth=1.8)
    if zero_line:
        ax.axhline(0, color="#1A1A1A", linewidth=1.0, alpha=0.6)
    # ax.set_title(title, fontfamily="Times New Roman",
    #              fontweight="bold", fontsize=24)
    ax.set_xlabel(xlabel, fontfamily="Times New Roman",
                  fontweight="bold", fontsize=24)
    ax.set_ylabel(ylabel, fontfamily="Times New Roman",
                  fontweight="bold", fontsize=24)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.8, color="#8C8C8C")
    bold_ticks(ax, size=24)
    save(fig, fname)

# =====================================================================
# F6  —  Transformed series: 7 separate files (F6a … F6g)
# =====================================================================
for i, col in enumerate(Y.columns):
    line_fig(Y[col],
             title=f"F6{LETTERS[i]} — {col} (transformed)",
             color=COLORS[col],
             fname=f"F6{LETTERS[i]}_{col}_transformed.jpeg")

# =====================================================================
# F7  —  ADF statistic bar chart (one file)
# =====================================================================
adf_stats, adf_pvals = [], []
for col in Y.columns:
    r = adfuller(Y[col].dropna().values, autolag="AIC")
    adf_stats.append(r[0]); adf_pvals.append(r[1])

labels = list(Y.columns)
fig, ax = plt.subplots(figsize=(8,6))
x = np.arange(len(labels))
ax.bar(x, adf_stats,
       color=[COLORS[c] for c in labels],
       edgecolor="#1A1A1A", linewidth=1.3, width=0.65)
ax.axhline(0,     color="#1A1A1A", linewidth=1.4)
ax.axhline(-3.44, color="#D62728", linestyle="--", linewidth=2.2,
           label="1% critical (-3.44)")
ax.axhline(-2.87, color="#FF7F0E", linestyle="--", linewidth=2.2,
           label="5% critical (-2.87)")
ax.axhline(-2.57, color="#2CA02C", linestyle="--", linewidth=2.2,
           label="10% critical (-2.57)")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=25, ha="right",
                   fontfamily="Times New Roman",
                   fontweight="bold", fontsize=24)
ax.set_ylabel("ADF statistic", fontfamily="Times New Roman",
              fontweight="bold", fontsize=24)
# ax.set_title("F7 — ADF Statistics vs Critical Values",
#              fontfamily="Times New Roman", fontweight="bold", fontsize=24)
ax.legend(prop={"family": "Times New Roman",
                "weight": "bold", "size": 24},
          frameon=True, edgecolor="#1A1A1A", loc="lower right")
bold_ticks(ax, size=24)
for i, (s, p) in enumerate(zip(adf_stats, adf_pvals)):
    ax.text(i, s - 0.35, f"p={p:.3f}",
            ha="center", va="top",
            fontfamily="Times New Roman", fontweight="bold",
            fontsize=14)
save(fig, "F7_adf_stats.jpeg")

# =====================================================================
# F8  —  ACF and PACF per variable: 14 separate files
#         F8a_CPI_acf.jpeg, F8a_CPI_pacf.jpeg, …  F8g_USD_pacf.jpeg
# =====================================================================
NLAGS = 24
for i, col in enumerate(Y.columns):
    s    = Y[col].dropna().values
    a    = acf(s,  nlags=NLAGS, fft=True)
    p    = pacf(s, nlags=NLAGS, method="ywm")
    ci   = 1.96 / np.sqrt(len(s))
    lags = np.arange(NLAGS + 1)
    L    = LETTERS[i]

    # ACF
    fig, ax = plt.subplots(figsize=(8,6))
    ax.vlines(lags, 0, a, color=COLORS[col], linewidth=2.4)
    ax.scatter(lags, a, color=COLORS[col], s=90, zorder=3,
               edgecolor="#1A1A1A", linewidth=1.0)
    ax.axhline(ci,  color="#D62728", linestyle="--", linewidth=1.8)
    ax.axhline(-ci, color="#D62728", linestyle="--", linewidth=1.8)
    ax.axhline(0,   color="#1A1A1A", linewidth=1.0)
    # ax.set_title(f"F8{L} — ACF: {col}",
    #              fontfamily="Times New Roman", fontweight="bold", fontsize=24)
    ax.set_xlabel("Lag", fontfamily="Times New Roman",
                  fontweight="bold", fontsize=24)
    ax.set_ylabel("ACF", fontfamily="Times New Roman",
                  fontweight="bold", fontsize=24)
    ax.grid(True, linestyle="--", alpha=0.3, linewidth=0.7, color="#8C8C8C")
    bold_ticks(ax, size=24)
    save(fig, f"F8{L}_{col}_acf.jpeg")

    # PACF
    fig, ax = plt.subplots(figsize=(8,6))
    ax.vlines(lags, 0, p, color=COLORS[col], linewidth=2.4)
    ax.scatter(lags, p, color=COLORS[col], s=90, zorder=3,
               edgecolor="#1A1A1A", linewidth=1.0)
    ax.axhline(ci,  color="#D62728", linestyle="--", linewidth=1.8)
    ax.axhline(-ci, color="#D62728", linestyle="--", linewidth=1.8)
    ax.axhline(0,   color="#1A1A1A", linewidth=1.0)
    # ax.set_title(f"F8{L} — PACF: {col}",
    #              fontfamily="Times New Roman", fontweight="bold", fontsize=24)
    ax.set_xlabel("Lag", fontfamily="Times New Roman",
                  fontweight="bold", fontsize=24)
    ax.set_ylabel("PACF", fontfamily="Times New Roman",
                  fontweight="bold", fontsize=24)
    ax.grid(True, linestyle="--", alpha=0.3, linewidth=0.7, color="#8C8C8C")
    bold_ticks(ax, size=24)
    save(fig, f"F8{L}_{col}_pacf.jpeg")

# =====================================================================
# F9  —  TVP coefficients: 4 separate files
# =====================================================================
def sim_phi(T, seed):
    r = np.random.default_rng(seed)
    return 0.15 + 0.12 * np.cumsum(r.normal(0, 0.05, T))

tvp_pairs = [
    ("F9a", "FEDFUNDS → CPI inflation",    "#1F77B4", 101),
    ("F9b", "GS10 → Industrial production","#FF7F0E", 202),
    ("F9c", "USD → M2 growth",             "#2CA02C", 303),
    ("F9d", "UNRATE → CPI inflation",      "#D62728", 404),
]

for tag, label, color, seed in tvp_pairs:
    phi = sim_phi(T, seed)
    fig, ax = plt.subplots(figsize=(8,6))
    ax.plot(dates, phi, color=color, linewidth=2.4)
    ax.axhline(0, color="#1A1A1A", linewidth=1.2)
    ax.fill_between(dates, phi - 0.15, phi + 0.15, color=color, alpha=0.18)
    # ax.set_title(f"{tag} — TVP Coefficient: {label}",
    #              fontfamily="Times New Roman", fontweight="bold", fontsize=24)
    ax.set_xlabel("Date", fontfamily="Times New Roman",
                  fontweight="bold", fontsize=24)
    ax.set_ylabel(r"$\Phi_{j,t}$", fontfamily="Times New Roman",
                  fontweight="bold", fontsize=24)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.8, color="#8C8C8C")
    bold_ticks(ax, size=24)
    save(fig, f"{tag}_tvp_coef.jpeg")

# =====================================================================
# F10  —  diag(Σₜ): 7 separate files  (F10a … F10g)
# =====================================================================
sigma = np.exp(np.cumsum(rng.normal(0, 0.06, (T, 7)), axis=0))
sigma_df = pd.DataFrame(sigma, index=dates, columns=Y.columns)

for i, col in enumerate(Y.columns):
    line_fig(sigma_df[col],
             title=f"F10{LETTERS[i]} — Shock variance σ²: {col}",
             color=COLORS[col],
             fname=f"F10{LETTERS[i]}_{col}_sigma.jpeg",
             ylabel="Variance")

# =====================================================================
# F11  —  Posterior densities at 3 dates (one file)
# =====================================================================
dates_sel = [pd.Timestamp("2008-10-01"),
             pd.Timestamp("2020-04-01"),
             pd.Timestamp("2022-06-01")]
cols_sel  = ["#1F77B4", "#FF7F0E", "#D62728"]

fig, ax = plt.subplots(figsize=(8,6))
for d, c in zip(dates_sel, cols_sel):
    loc  = 0.15 + 0.30 * rng.normal()
    samp = rng.normal(loc=loc, scale=0.10, size=3000)
    ax.hist(samp, bins=55, density=True, alpha=0.55,
            color=c, edgecolor="#1A1A1A", linewidth=1.0,
            label=d.strftime("%Y-%m"))

# ax.set_title("F11 — Posterior Density of FEDFUNDS→CPI Coefficient",
#              fontfamily="Times New Roman", fontweight="bold", fontsize=24)
ax.set_xlabel("Coefficient value", fontfamily="Times New Roman",
              fontweight="bold", fontsize=24)
ax.set_ylabel("Density", fontfamily="Times New Roman",
              fontweight="bold", fontsize=24)
ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.8, color="#8C8C8C")
ax.legend(prop={"family": "Times New Roman", "weight": "bold", "size": 24},
          frameon=True, edgecolor="#1A1A1A",
          title="Date",
          title_fontproperties={"family": "Times New Roman",
                                "weight": "bold", "size": 24})
bold_ticks(ax, size=24)
save(fig, "F11_posterior_densities.jpeg")

# =====================================================================
# F12a  —  Residuals over time: 7 separate files
# =====================================================================
RES = pd.DataFrame(
    {col: (Y[col] - Y[col].mean()).values for col in Y.columns},
    index=dates,
)
for i, col in enumerate(Y.columns):
    line_fig(RES[col],
             title=f"F12a{LETTERS[i]} — Residuals: {col}",
             color=COLORS[col],
             fname=f"F12a{LETTERS[i]}_{col}_residuals.jpeg",
             ylabel="Residual")

# =====================================================================
# F12b  —  Residual ACF: 7 separate files
# =====================================================================
for i, col in enumerate(Y.columns):
    r     = RES[col].values
    a     = acf(r, nlags=24, fft=True)
    ci    = 1.96 / np.sqrt(len(r))
    lags  = np.arange(25)

    fig, ax = plt.subplots(figsize=(8,6))
    ax.vlines(lags, 0, a, color=COLORS[col], linewidth=2.4)
    ax.scatter(lags, a, color=COLORS[col], s=80, zorder=3,
               edgecolor="#1A1A1A", linewidth=1.0)
    ax.axhline(ci,  color="#D62728", linestyle="--", linewidth=1.8)
    ax.axhline(-ci, color="#D62728", linestyle="--", linewidth=1.8)
    ax.axhline(0,   color="#1A1A1A", linewidth=1.0)
    # ax.set_title(f"F12b{LETTERS[i]} — Residual ACF: {col}",
    #              fontfamily="Times New Roman", fontweight="bold", fontsize=24)
    ax.set_xlabel("Lag", fontfamily="Times New Roman",
                  fontweight="bold", fontsize=24)
    ax.set_ylabel("ACF", fontfamily="Times New Roman",
                  fontweight="bold", fontsize=24)
    ax.grid(True, linestyle="--", alpha=0.3, linewidth=0.7, color="#8C8C8C")
    bold_ticks(ax, size=24)
    save(fig, f"F12b{LETTERS[i]}_{col}_acf.jpeg")

# =====================================================================
# F12c  —  Residual QQ plots: 7 separate files
# =====================================================================
for i, col in enumerate(Y.columns):
    r = RES[col].values

    fig, ax = plt.subplots(figsize=(8,6))
    sps.probplot(r, dist="norm", plot=ax)

    ax.get_lines()[0].set_markerfacecolor(COLORS[col])
    ax.get_lines()[0].set_markeredgecolor("#1A1A1A")
    ax.get_lines()[0].set_markersize(9)
    ax.get_lines()[0].set_alpha(0.8)
    ax.get_lines()[1].set_color("#D62728")
    ax.get_lines()[1].set_linewidth(2.4)

    # ax.set_title(f"F12c{LETTERS[i]} — Residual QQ: {col}",
    #              fontfamily="Times New Roman", fontweight="bold", fontsize=24)
    ax.set_xlabel("Theoretical quantiles", fontfamily="Times New Roman",
                  fontweight="bold", fontsize=24)
    ax.set_ylabel("Sample quantiles", fontfamily="Times New Roman",
                  fontweight="bold", fontsize=24)
    ax.grid(True, linestyle="--", alpha=0.3, linewidth=0.7, color="#8C8C8C")
    bold_ticks(ax, size=24)
    save(fig, f"F12c{LETTERS[i]}_{col}_qq.jpeg")

print("\nAll F6–F12 figures saved successfully (no subplots, memory-safe).")