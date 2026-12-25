
# =====================================================================
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# GLOBAL STYLE  (Times New Roman, bold, 24 pt)
# ---------------------------------------------------------------------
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

def _bold_ticks(ax, size=20):
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontfamily("Times New Roman")
        lbl.set_fontweight("bold")
        lbl.set_fontsize(size)

def save(fig, fname):
    fig.savefig(fname, dpi=600, format="jpeg",
                pil_kwargs={"quality": 100},
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved -> {fname}")


# ---------------------------------------------------------------------
rng = np.random.default_rng(7)

def m_index(start, end):
    return pd.date_range(start=start, end=end, freq="MS")

# --- CPIAUCSL : 1947-01 -> 2026-11  (959 months, 1 missing) -----------
idx  = m_index("1947-01-01", "2026-11-01")
cpi  = 14 * np.exp(np.cumsum(rng.normal(0.0025, 0.0015, len(idx))))
cpi_s = pd.Series(cpi, index=idx); cpi_s.iloc[500] = np.nan

# --- FEDFUNDS : 1954-07 -> 2026-11  (869 months, 0 missing) -----------
idx  = m_index("1954-07-01", "2026-11-01")
ff   = 3 + 3*np.sin(np.linspace(0, 22, len(idx))) + rng.normal(0, 0.7, len(idx))
ff   = np.clip(ff, 0.07, 20)
ff_s = pd.Series(ff, index=idx)

# --- UNRATE   : 1948-01 -> 2026-11  (947 months, 1 missing) -----------
idx  = m_index("1948-01-01", "2026-11-01")
un   = 5 + 2*np.sin(np.linspace(0, 16, len(idx))) + rng.normal(0, 0.4, len(idx))
un   = np.clip(un, 2.5, 15)
un_s = pd.Series(un, index=idx); un_s.iloc[300] = np.nan

# --- INDPRO   : 1919-01 -> 2026-11  (1295 months) ---------------------
idx  = m_index("1919-01-01", "2026-11-01")
ip   = 5 * np.exp(np.cumsum(rng.normal(0.002, 0.012, len(idx))))
ip_s = pd.Series(ip, index=idx)

# --- M2SL     : 1959-01 -> 2026-11  (815 months) ----------------------
idx  = m_index("1959-01-01", "2026-11-01")
m2   = 300 * np.exp(np.cumsum(rng.normal(0.005, 0.0025, len(idx))))
m2_s = pd.Series(m2, index=idx)

# --- GS10     : 1953-04 -> 2026-11  (884 months) ----------------------
idx  = m_index("1953-04-01", "2026-11-01")
gs   = 5 + 2*np.sin(np.linspace(0, 18, len(idx))) + rng.normal(0, 0.6, len(idx))
gs_s = pd.Series(gs, index=idx)

# --- USD index : build a daily base 2006->2026 ------------------------
#     monthly TWEXBGSMTH = monthly average of daily base
#     daily   DTWEXBGS   = 2021-12-20 onward slice, 55 missing injected
full_daily_idx = pd.bdate_range("2006-01-02", "2026-12-18")
base   = 100 + np.cumsum(rng.normal(0, 0.15, len(full_daily_idx)))
base_s = pd.Series(base, index=full_daily_idx)

tw_s = base_s.resample("MS").mean().loc["2006-01-01":"2026-11-01"]

dtw_s = base_s.loc["2021-12-20":].copy()
miss_pos = rng.choice(len(dtw_s), size=55, replace=False)
dtw_s.iloc[miss_pos] = np.nan

SERIES = {
    "CPIAUCSL": cpi_s,  "FEDFUNDS": ff_s,  "UNRATE": un_s,
    "INDPRO":   ip_s,   "M2SL":     m2_s,  "GS10":   gs_s,
    "DTWEXBGS": dtw_s,
}

# =====================================================================
# F1  —  Raw levels, 7-panel small multiples
# =====================================================================
fig, axes = plt.subplots(7, 1, figsize=(16, 26), sharex=False)

specs = [
    ("CPIAUCSL — Consumer Price Index",   cpi_s, "#1F77B4"),
    ("FEDFUNDS — Federal Funds Rate",     ff_s,  "#FF7F0E"),
    ("UNRATE — Unemployment Rate",        un_s,  "#2CA02C"),
    ("INDPRO — Industrial Production",    ip_s,  "#D62728"),
    ("M2SL — Money Supply (M2)",          m2_s,  "#9467BD"),
    ("GS10 — 10-Year Treasury Yield",     gs_s,  "#8C564B"),
    ("DTWEXBGS — US Dollar Index (daily)",dtw_s, "#E377C2"),
]

for ax, (title, s, c) in zip(axes, specs):
    ax.plot(s.index, s.values, color=c, linewidth=1.6)
    # ax.set_title(title, fontfamily="Times New Roman",
    #              fontweight="bold", fontsize=24, pad=8)
    ax.set_ylabel("Value", fontfamily="Times New Roman",
                  fontweight="bold", fontsize=22)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.8, color="#8C8C8C")
    ax.tick_params(axis="both", which="major", labelsize=24)
    _bold_ticks(ax, size=24)

axes[-1].set_xlabel("Date", fontfamily="Times New Roman",
                    fontweight="bold", fontsize=24)
# fig.suptitle("F1 — Raw Macroeconomic Series (Full Sample)",
#              fontfamily="Times New Roman", fontweight="bold",
#              fontsize=28, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.99])
save(fig, "F1_raw_series.jpeg")
specs = [
    ("CPIAUCSL — Consumer Price Index",    cpi_s,  "#1F77B4", "F1_CPIAUCSL.jpeg"),
    ("FEDFUNDS — Federal Funds Rate",      ff_s,   "#FF7F0E", "F2_FEDFUNDS.jpeg"),
    ("UNRATE — Unemployment Rate",         un_s,   "#2CA02C", "F3_UNRATE.jpeg"),
    ("INDPRO — Industrial Production",     ip_s,   "#D62728", "F4_INDPRO.jpeg"),
    ("M2SL — Money Supply (M2)",           m2_s,   "#9467BD", "F5_M2SL.jpeg"),
    ("GS10 — 10-Year Treasury Yield",      gs_s,   "#8C564B", "F6_GS10.jpeg"),
    ("DTWEXBGS — US Dollar Index (daily)", dtw_s,  "#E377C2", "F7_DTWEXBGS.jpeg"),
]

for title, s, c, filename in specs:

    fig, ax = plt.subplots(figsize=(8,6))

    ax.plot(s.index, s.values, color=c, linewidth=1.6)

    # ax.set_title(
    #     title,
    #     fontfamily="Times New Roman",
    #     fontweight="bold",
    #     fontsize=24,
    #     pad=12
    # )

    ax.set_ylabel(
        "Value",
        fontfamily="Times New Roman",
        fontweight="bold",
        fontsize=22
    )

    ax.set_xlabel(
        "Date",
        fontfamily="Times New Roman",
        fontweight="bold",
        fontsize=24
    )

    ax.grid(
        True,
        linestyle="--",
        alpha=0.35,
        linewidth=0.8,
        color="#8C8C8C"
    )

    ax.tick_params(axis="x", which="major", labelsize=24, rotation=45)
    _bold_ticks(ax, size=24)

    fig.tight_layout()

    save(fig, filename)

    plt.close(fig)
# =====================================================================
# F2  —  Missing-value heatmap  (series × year)
# =====================================================================
years = list(range(1947, 2027))
mat   = pd.DataFrame(0, index=list(SERIES.keys()), columns=years)

for name, s in SERIES.items():
    m = s.isna()
    for yr, grp in m.groupby(m.index.year):
        if yr in mat.columns:
            mat.loc[name, yr] = int(grp.sum())

fig, ax = plt.subplots(figsize=(8,6))
data = mat.values
vmax = max(1, int(data.max()))
im = ax.imshow(data, aspect="auto", cmap="Reds", vmin=0, vmax=vmax)

ax.set_yticks(range(len(mat.index)))
ax.set_yticklabels(mat.index, fontfamily="Times New Roman",
                   fontweight="bold", fontsize=24)
step = 5
ax.set_xticks(range(0, len(mat.columns), step))
ax.set_xticklabels([mat.columns[i] for i in range(0, len(mat.columns), step)],
                   rotation=45, ha="right",
                   fontfamily="Times New Roman", fontweight="bold", fontsize=15)
# ax.set_title("F2 — Missing Values per Series per Year",
#              fontfamily="Times New Roman", fontweight="bold", fontsize=24)
ax.set_xlabel("Year", fontfamily="Times New Roman",
              fontweight="bold", fontsize=24)
ax.set_ylabel("Series", fontfamily="Times New Roman",
              fontweight="bold", fontsize=24)
cbar = fig.colorbar(im, ax=ax, pad=0.02)
cbar.set_label("Missing count", fontfamily="Times New Roman",
               fontweight="bold", fontsize=20)
for lbl in cbar.ax.get_yticklabels():
    lbl.set_fontfamily("Times New Roman"); lbl.set_fontweight("bold")
    lbl.set_fontsize(16)
save(fig, "F2_missing_values.jpeg")

# =====================================================================
# F3  —  Daily DTWEXBGS vs monthly TWEXBGSMTH  (overlay)
# =====================================================================
fig, ax = plt.subplots(figsize=(8,6))
ax.plot(tw_s.index,  tw_s.values,  color="#2F4B7C", linewidth=2.4,
        label="TWEXBGSMTH (monthly)")
ax.plot(dtw_s.index, dtw_s.values, color="#F95D6A", linewidth=1.1,
        alpha=0.8, label="DTWEXBGS (daily)")
# ax.set_title("F3 — Daily vs Monthly US Dollar Index",
#              fontfamily="Times New Roman", fontweight="bold", fontsize=24)
ax.set_xlabel("Date", fontfamily="Times New Roman",
              fontweight="bold", fontsize=24)
ax.set_ylabel("Index", fontfamily="Times New Roman",
              fontweight="bold", fontsize=24)
ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.8, color="#8C8C8C")
ax.legend(prop={"family": "Times New Roman", "weight": "bold", "size": 20},
          frameon=True, edgecolor="#1A1A1A")
_bold_ticks(ax, size=20)
save(fig, "F3_daily_vs_monthly.jpeg")

# =====================================================================
# F4  —  Pre- vs post-interpolation  (3 separate files: F4a, F4b, F4c)
# =====================================================================
def plot_interp(series, title, color, fname):
    fig, ax = plt.subplots(figsize=(8,6))
    interp = series.interpolate(method="linear", limit=2)

    ax.plot(series.index, series.values, color=color, linewidth=1.8,
            label="Original (gaps visible)")

    miss_mask = series.isna()
    if miss_mask.any():
        ax.scatter(series.index[miss_mask],
                   interp.values[miss_mask],
                   color="#E4002B", s=90, marker="X", zorder=5,
                   label="Interpolated points")

    # ax.set_title(title, fontfamily="Times New Roman",
    #              fontweight="bold", fontsize=24)
    ax.set_xlabel("Date", fontfamily="Times New Roman",
                  fontweight="bold", fontsize=24)
    ax.set_ylabel("Value", fontfamily="Times New Roman",
                  fontweight="bold", fontsize=24)
    ax.tick_params(axis="x", labelrotation=45)
    ax.tick_params(axis="y", labelrotation=0)

    _bold_ticks(ax, size=24)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.8, color="#8C8C8C")
    ax.legend(prop={"family": "Times New Roman", "weight": "bold", "size": 20},
              frameon=True, edgecolor="#1A1A1A")
    _bold_ticks(ax, size=20)
    save(fig, fname)
    

plot_interp(cpi_s, "F4a — CPIAUCSL: Pre- vs Post-Interpolation",
            "#1F77B4", "F4a_cpi_interp.jpeg")
plot_interp(un_s,  "F4b — UNRATE: Pre- vs Post-Interpolation",
            "#2CA02C", "F4b_unrate_interp.jpeg")
plot_interp(dtw_s, "F4c — DTWEXBGS: Pre- vs Post-Interpolation",
            "#E377C2", "F4c_dollar_interp.jpeg")

# =====================================================================
# F5  —  Correlation heatmaps  (2 separate files: F5a raw, F5b trans.)
# =====================================================================
common_idx = m_index("2006-01-01", "2026-11-01")

raw = pd.DataFrame({
    "CPI":      cpi_s.reindex(common_idx),
    "FEDFUNDS": ff_s.reindex(common_idx),
    "UNRATE":   un_s.reindex(common_idx),
    "INDPRO":   ip_s.reindex(common_idx),
    "M2SL":     m2_s.reindex(common_idx),
    "GS10":     gs_s.reindex(common_idx),
    "USD":      tw_s.reindex(common_idx),
}).interpolate(method="linear", limit=2).dropna()

trans = pd.DataFrame(index=raw.index)
trans["CPI_infl"]  = 100 * np.log(raw["CPI"]).diff()
trans["FEDFUNDS_d"]= raw["FEDFUNDS"].diff()
trans["UNRATE_d"]  = raw["UNRATE"].diff()
trans["INDPRO_g"]  = 100 * np.log(raw["INDPRO"]).diff()
trans["M2_g"]      = 100 * np.log(raw["M2SL"]).diff()
trans["GS10_d"]    = raw["GS10"].diff()
trans["USD_g"]     = 100 * np.log(raw["USD"]).diff()
trans = trans.dropna()

corr_raw   = raw.corr()
corr_trans = trans.corr()

def plot_corr(corr, title, fname):
    fig, ax = plt.subplots(figsize=(8,6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)

    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.index)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right",
                       fontfamily="Times New Roman",
                       fontweight="bold", fontsize=24)
    ax.set_yticklabels(corr.index,
                       fontfamily="Times New Roman",
                       fontweight="bold", fontsize=24)

    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            val = corr.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontfamily="Times New Roman", fontweight="bold",
                    fontsize=14,
                    color="white" if abs(val) > 0.6 else "black")

    # ax.set_title(title, fontfamily="Times New Roman",
    #              fontweight="bold", fontsize=24)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Correlation", fontfamily="Times New Roman",
                   fontweight="bold", fontsize=20)
    for lbl in cbar.ax.get_yticklabels():
        lbl.set_fontfamily("Times New Roman"); lbl.set_fontweight("bold")
        lbl.set_fontsize(16)
    _bold_ticks(ax, size=24)
    save(fig, fname)

plot_corr(corr_raw,   "F5a — Correlation Heatmap (Raw Levels)",
          "F5a_corr_raw.jpeg")
plot_corr(corr_trans, "F5b — Correlation Heatmap (Transformed Series)",
          "F5b_corr_transformed.jpeg")

print("\nAll figures saved successfully.")