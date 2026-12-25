# =====================================================================
#  F13 – F29  |  Dummy data  |  Times New Roman bold 24pt  |  JPEG 600 DPI
# =====================================================================
import gc
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import networkx as nx
    HAS_NX = True
except ImportError:
    HAS_NX = False
    print("WARNING: networkx not installed -> F25/F26 skipped. pip install networkx")

# ---------------------------------------------------------------------
# GLOBAL STYLE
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
    "legend.fontsize":    20,
    "figure.titlesize":   26,
    "axes.edgecolor":     "#1A1A1A",
    "axes.linewidth":     1.8,
    "xtick.major.width":  1.4,
    "ytick.major.width":  1.4,
})

def bold_ticks(ax, size=16):
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontfamily("Times New Roman")
        lbl.set_fontweight("bold")
        lbl.set_fontsize(size)

def save(fig, fname):
    fig.savefig(fname, dpi=600, format="jpeg",
                pil_kwargs={"quality": 100},
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    gc.collect()
    print(f"  saved -> {fname}")

# ---------------------------------------------------------------------
# DUMMY DATA
# ---------------------------------------------------------------------
dates = pd.date_range("2006-01-01", "2026-11-01", freq="MS")
T     = len(dates)
K     = 7
COLS  = ["CPI_infl", "FEDFUNDS_d", "UNRATE_d", "INDPRO_g",
         "M2_g", "GS10_d", "USD_g"]
COLORS = {
    "CPI_infl":   "#1F77B4",
    "FEDFUNDS_d": "#FF7F0E",
    "UNRATE_d":   "#2CA02C",
    "INDPRO_g":   "#D62728",
    "M2_g":       "#9467BD",
    "GS10_d":     "#8C564B",
    "USD_g":      "#E377C2",
}
rng = np.random.default_rng(7)

def sim_gfevd_time_varying(T, K, seed, base_tci=55):
    """Theta[t,i,j] = share of i's FEV explained by j; row sums = 1."""
    r = np.random.default_rng(seed)
    W = np.zeros((T, K, K))
    for t in range(T):
        intensity = base_tci + 18 * np.sin(2*np.pi * t / T * 2) + r.normal(0, 3)
        intensity = np.clip(intensity, 25, 85) / 100.0
        off = r.uniform(0.05, 1.0, size=(K, K))
        np.fill_diagonal(off, 0.0)
        for i in range(K):
            row_int = np.clip(intensity * r.uniform(0.7, 1.3), 0.15, 0.95)
            off_row = off[i] / off[i].sum() * row_int
            W[t, i] = off_row
            W[t, i, i] = 1.0 - off_row.sum()
    return W

def sim_quantile_gfevd(T, K, seed, tau):
    r = np.random.default_rng(seed)
    base = 55
    if tau < 0.25:    base = 70     # tail amplification
    elif tau > 0.75:  base = 62
    W = np.zeros((T, K, K))
    for t in range(T):
        intensity = base + 12 * np.sin(2*np.pi * t / T * 2) + r.normal(0, 3)
        intensity = np.clip(intensity, 25, 90) / 100.0
        off = r.uniform(0.05, 1.0, size=(K, K))
        np.fill_diagonal(off, 0.0)
        for i in range(K):
            row_int = np.clip(intensity * r.uniform(0.7, 1.3), 0.15, 0.95)
            off_row = off[i] / off[i].sum() * row_int
            W[t, i] = off_row
            W[t, i, i] = 1.0 - off_row.sum()
    return W

Theta_t = sim_gfevd_time_varying(T, K, seed=42)      # T x K x K

# derived series
def tci_from_theta(Theta):
    """TCI(t) in percent; Theta is T x K x K."""
    return np.array([
        100.0 * (1.0 - np.trace(Theta[t]) / Theta.shape[1])
        for t in range(Theta.shape[0])
    ])

def directional_from_theta(Theta):
    """TO and FROM per variable (T x K), in percent."""
    T_, K_, _ = Theta.shape
    TO = np.zeros((T_, K_))
    FROM = np.zeros((T_, K_))
    for t in range(T_):
        for i in range(K_):
            TO[t, i]   = 100.0 * (Theta[t, i, :].sum() - Theta[t, i, i])
            FROM[t, i] = 100.0 * (Theta[t, :, i].sum() - Theta[t, i, i])
    return TO, FROM

TCI = tci_from_theta(Theta_t)
TO, FROM = directional_from_theta(Theta_t)
NET = TO - FROM

Theta_avg = Theta_t.mean(axis=0)     # K x K
TO_avg    = TO.mean(axis=0)
FROM_avg  = FROM.mean(axis=0)
NET_avg   = NET.mean(axis=0)

# quantile models
TAUS = [0.05, 0.50, 0.95]
qTheta = {tau: sim_quantile_gfevd(T, K, seed=int(tau*1000) + 5, tau=tau)
          for tau in TAUS}
qTCI   = {tau: tci_from_theta(qTheta[tau]) for tau in TAUS}
qTheta_avg = {tau: qTheta[tau].mean(axis=0) for tau in TAUS}
qNET_avg   = {tau: (directional_from_theta(qTheta[tau])[0]
                    - directional_from_theta(qTheta[tau])[1]).mean(axis=0)
              for tau in TAUS}

# =====================================================================
# REUSABLE PLOT FUNCTIONS
# =====================================================================
RECESSIONS = [(pd.Timestamp("2007-12-01"), pd.Timestamp("2009-06-01")),
              (pd.Timestamp("2020-02-01"), pd.Timestamp("2020-04-01"))]

def shade_recessions(ax):
    for s, e in RECESSIONS:
        ax.axvspan(s, e, color="#C8C8C8", alpha=0.5, linewidth=0)

def heatmap_square(mat, title, fname, cbar_label="GFEVD share",
                   vmin=0.0, vmax=None, cmap="Blues"):
    fig, ax = plt.subplots(figsize=(8,6))
    if vmax is None:
        vmax = float(np.nanmax(mat))
    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    K_ = mat.shape[0]
    ax.set_xticks(range(K_)); ax.set_yticks(range(K_))
    ax.set_xticklabels(COLS, rotation=45, ha="right",
                       fontfamily="Times New Roman",
                       fontweight="bold", fontsize=24)
    ax.set_yticklabels(COLS, fontfamily="Times New Roman",
                       fontweight="bold", fontsize=24)
    for i in range(K_):
        for j in range(K_):
            v = mat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontfamily="Times New Roman", fontweight="bold",
                    fontsize=13,
                    color="white" if v > 0.5*(vmin+vmax) else "black")
    # ax.set_title(title, fontfamily="Times New Roman",
    #              fontweight="bold", fontsize=24)
    ax.set_xlabel("From (shock origin)", fontfamily="Times New Roman",
                  fontweight="bold", fontsize=24)
    ax.set_ylabel("To (receiver)", fontfamily="Times New Roman",
                  fontweight="bold", fontsize=24)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(cbar_label, fontfamily="Times New Roman",
                   fontweight="bold", fontsize=24)
    for lbl in cbar.ax.get_yticklabels():
        lbl.set_fontfamily("Times New Roman")
        lbl.set_fontweight("bold"); lbl.set_fontsize(20)
    bold_ticks(ax, size=20)
    save(fig, fname)

def heatmap_time(mat, title, fname, cbar_label="Net connectedness (%)",
                 cmap="RdBu_r", vmin=-60, vmax=60):
    """mat is K x T."""
    fig, ax = plt.subplots(figsize=(8,6))
    im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
    K_, T_ = mat.shape
    ax.set_yticks(range(K_))
    ax.set_yticklabels(COLS, fontfamily="Times New Roman",
                       fontweight="bold", fontsize=24)
    step = max(1, T_ // 12)
    ax.set_xticks(range(0, T_, step))
    ax.set_xticklabels([dates[i].strftime("%Y-%m") for i in range(0, T_, step)],
                       rotation=45, ha="right",
                       fontfamily="Times New Roman",
                       fontweight="bold", fontsize=24)
    # ax.set_title(title, fontfamily="Times New Roman",
    #              fontweight="bold", fontsize=24)
    ax.set_xlabel("Date", fontfamily="Times New Roman",
                  fontweight="bold", fontsize=24)
    ax.set_ylabel("Variable", fontfamily="Times New Roman",
                  fontweight="bold", fontsize=24)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(cbar_label, fontfamily="Times New Roman",
                   fontweight="bold", fontsize=24)
    for lbl in cbar.ax.get_yticklabels():
        lbl.set_fontfamily("Times New Roman")
        lbl.set_fontweight("bold"); lbl.set_fontsize(20)
    bold_ticks(ax, size=20)
    save(fig, fname)

def multiline_fig(df, title, fname, ylabel="Value", legend_ncol=2):
    fig, ax = plt.subplots(figsize=(8,6))
    for col in df.columns:
        ax.plot(df.index, df[col].values,
                color=COLORS[col], linewidth=1.6, label=col)
    # ax.set_title(title, fontfamily="Times New Roman",
    #              fontweight="bold", fontsize=24)
    ax.set_xlabel("Date", fontfamily="Times New Roman",
                  fontweight="bold", fontsize=24)
    ax.set_ylabel(ylabel, fontfamily="Times New Roman",
                  fontweight="bold", fontsize=24)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.8, color="#8C8C8C")
    ax.legend(prop={"family": "Times New Roman",
                    "weight": "bold", "size": 18},
              frameon=True, edgecolor="#1A1A1A",
              ncol=legend_ncol, loc="best")
    bold_ticks(ax, size=24)
    save(fig, fname)

def bar_3groups(a, b, c, labels_a, labels_b, labels_c,
                title, fname, ylabel="% of FEV",fontsize=24):
    fig, ax = plt.subplots(figsize=(8,6))
    x = np.arange(K); w = 0.27
    ax.bar(x - w, a, width=w, color="#1F77B4",
           edgecolor="#1A1A1A", linewidth=1.2, label=labels_a)
    ax.bar(x,     b, width=w, color="#FF7F0E",
           edgecolor="#1A1A1A", linewidth=1.2, label=labels_b)
    ax.bar(x + w, c, width=w, color="#2CA02C",
           edgecolor="#1A1A1A", linewidth=1.2, label=labels_c)
    ax.axhline(0, color="#1A1A1A", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(COLS, rotation=45, ha="right",
                       fontfamily="Times New Roman",
                       fontweight="bold", fontsize=16)
    # ax.set_title(title, fontfamily="Times New Roman",
    #              fontweight="bold", fontsize=24)
    ax.set_ylabel(ylabel, fontfamily="Times New Roman",
                  fontweight="bold", fontsize=24)
    ax.set_xlabel("Variable", fontfamily="Times New Roman",
                  fontweight="bold", fontsize=24)
    ax.legend(prop={"family": "Times New Roman",
                    "weight": "bold", "size": 18},
              frameon=True, edgecolor="#1A1A1A")
    ax.grid(True, linestyle="--", alpha=0.3, linewidth=0.7,
            color="#8C8C8C", axis="y")
    bold_ticks(ax, size=24)
    save(fig, fname)

# =====================================================================
# F13  —  Full-sample average GFEVD heatmap
# =====================================================================
heatmap_square(Theta_avg,
               "F13 — Full-Sample Average GFEVD",
               "F13_gfevd_average.jpeg",
               cbar_label="GFEVD share")

# =====================================================================
# F14  —  GFEVD at 3 dates (3 separate files)
# =====================================================================
date_snaps = [(pd.Timestamp("2008-10-01"), "F14a"),
              (pd.Timestamp("2020-04-01"), "F14b"),
              (pd.Timestamp("2022-06-01"), "F14c")]
for d, tag in date_snaps:
    idx = dates.get_indexer([d], method="nearest")[0]
    heatmap_square(Theta_t[idx],
                   f"{tag} — GFEVD on {dates[idx].strftime('%Y-%m')}",
                   f"{tag}_gfevd_snapshot.jpeg",
                   cbar_label="GFEVD share")

# =====================================================================
# F15  —  Average TO / FROM / NET per variable
# =====================================================================
bar_3groups(TO_avg, FROM_avg, NET_avg,
            "TO", "FROM", "NET",
            "F15 — Average TO / FROM / NET Connectedness",
            "F15_to_from_net.jpeg")

# =====================================================================
# F16  —  TCI over time with recession shading
# =====================================================================
fig, ax = plt.subplots(figsize=(8,6))
shade_recessions(ax)
ax.plot(dates, TCI, color="#1F77B4", linewidth=2.4)
# ax.set_title("F16 — Total Connectedness Index over Time",
#              fontfamily="Times New Roman", fontweight="bold", fontsize=24)
ax.set_xlabel("Date", fontfamily="Times New Roman",
              fontweight="bold", fontsize=24)
ax.set_ylabel("TCI (%)", fontfamily="Times New Roman",
              fontweight="bold", fontsize=24)
ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.8, color="#8C8C8C")
bold_ticks(ax, size=24)
save(fig, "F16_tci_time.jpeg")

# =====================================================================
# F17  —  Directional TO and FROM (2 separate files, 7 lines each)
# =====================================================================
TO_df   = pd.DataFrame(TO,   index=dates, columns=COLS)
FROM_df = pd.DataFrame(FROM, index=dates, columns=COLS)
multiline_fig(TO_df,
              "F17a — Directional TO Connectedness over Time",
              "F17a_directional_to.jpeg",
              ylabel="TO (%)")
multiline_fig(FROM_df,
              "F17b — Directional FROM Connectedness over Time",
              "F17b_directional_from.jpeg",
              ylabel="FROM (%)")

# =====================================================================
# F18  —  Net connectedness heatmap (variables × time)
# =====================================================================
NET_T = NET.T          # transpose → K x T
heatmap_time(NET_T,
             "F18 — Net Connectedness over Time",
             "F18_net_heatmap.jpeg",
             cbar_label="NET (%)", vmin=-60, vmax=60)

# =====================================================================
# F19  —  Net Pairwise Directional Connectedness (averaged NPDC matrix)
# =====================================================================
NPDC = 100.0 * (Theta_avg - Theta_avg.T)
np.fill_diagonal(NPDC, 0.0)
heatmap_square(NPDC,
               "F19 — Net Pairwise Directional Connectedness",
               "F19_npdc_heatmap.jpeg",
               cbar_label="NPDC (%)",
               vmin=-30, vmax=30, cmap="RdBu_r")

# =====================================================================
# F20  —  TCI at 3 quantiles (multi-line, single axes)
# =====================================================================
fig, ax = plt.subplots(figsize=(8,6))
q_colors = {0.05: "#D62728", 0.50: "#1F77B4", 0.95: "#2CA02C"}
for tau in TAUS:
    ax.plot(dates, qTCI[tau], color=q_colors[tau], linewidth=2.2,
            label=f"τ = {tau:.2f}")
# ax.set_title("F20 — TCI across Quantiles over Time",
#              fontfamily="Times New Roman", fontweight="bold", fontsize=24)
ax.set_xlabel("Date", fontfamily="Times New Roman",
              fontweight="bold", fontsize=24)
ax.set_ylabel("TCI (%)", fontfamily="Times New Roman",
              fontweight="bold", fontsize=24)
ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.8, color="#8C8C8C")
ax.legend(prop={"family": "Times New Roman",
                "weight": "bold", "size": 18},
          frameon=True, edgecolor="#1A1A1A")
bold_ticks(ax, size=24)
save(fig, "F20_tci_quantiles.jpeg")

# =====================================================================
# F21  —  Average TCI by quantile
# =====================================================================
fig, ax = plt.subplots(figsize=(8,6))
avg_tci = [float(qTCI[t].mean()) for t in TAUS]
bar_cols = [q_colors[t] for t in TAUS]
ax.bar(range(len(TAUS)), avg_tci, color=bar_cols,
       edgecolor="#1A1A1A", linewidth=1.4, width=0.6)
ax.set_xticks(range(len(TAUS)))
ax.set_xticklabels([f"τ = {t:.2f}" for t in TAUS],
                   fontfamily="Times New Roman",
                   fontweight="bold", fontsize=18)
# ax.set_title("F21 — Average TCI by Quantile",
#              fontfamily="Times New Roman", fontweight="bold", fontsize=24)
ax.set_ylabel("Average TCI (%)", fontfamily="Times New Roman",
              fontweight="bold", fontsize=24)
ax.set_xlabel("Quantile", fontfamily="Times New Roman",
              fontweight="bold", fontsize=24)
ax.grid(True, linestyle="--", alpha=0.3, linewidth=0.7,
        color="#8C8C8C", axis="y")
for i, v in enumerate(avg_tci):
    ax.text(i, v + 0.5, f"{v:.1f}", ha="center", va="bottom",
            fontfamily="Times New Roman", fontweight="bold", fontsize=16)
bold_ticks(ax, size=24)
save(fig, "F21_tci_by_quantile.jpeg")

# =====================================================================
# F22  —  GFEVD at each quantile (3 separate files)
# =====================================================================
q_tags = {0.05: "F22a", 0.50: "F22b", 0.95: "F22c"}
for tau in TAUS:
    heatmap_square(qTheta_avg[tau],
                   f"{q_tags[tau]} — Average GFEVD at τ = {tau:.2f}",
                   f"{q_tags[tau]}_gfevd_tau{int(tau*100):02d}.jpeg",
                   cbar_label="GFEVD share")

# =====================================================================
# F23  —  NET connectedness at 3 quantiles (grouped bar)
# =====================================================================
fig, ax = plt.subplots(figsize=(8,6))
x = np.arange(K); w = 0.27
for j, tau in enumerate(TAUS):
    ax.bar(x + (j - 1) * w, qNET_avg[tau], width=w,
           color=q_colors[tau], edgecolor="#1A1A1A",
           linewidth=1.2, label=f"τ = {tau:.2f}")
ax.axhline(0, color="#1A1A1A", linewidth=1.2)
ax.set_xticks(x)
ax.set_xticklabels(COLS, rotation=45, ha="right",
                   fontfamily="Times New Roman",
                   fontweight="bold", fontsize=16)
# ax.set_title("F23 — NET Connectedness by Quantile",
#              fontfamily="Times New Roman", fontweight="bold", fontsize=24)
ax.set_ylabel("NET (%)", fontfamily="Times New Roman",
              fontweight="bold", fontsize=24)
ax.set_xlabel("Variable", fontfamily="Times New Roman",
              fontweight="bold", fontsize=24)
ax.legend(prop={"family": "Times New Roman",
                "weight": "bold", "size": 18},
          frameon=True, edgecolor="#1A1A1A")
ax.grid(True, linestyle="--", alpha=0.3, linewidth=0.7,
        color="#8C8C8C", axis="y")
bold_ticks(ax, size=24)
save(fig, "F23_net_by_quantile.jpeg")

# =====================================================================
# F24  —  Tail-risk amplification: TCI(0.05) − TCI(0.50)
# =====================================================================
fig, ax = plt.subplots(figsize=(8,6))
shade_recessions(ax)
ax.plot(dates, qTCI[0.05] - qTCI[0.50],
        color="#D62728", linewidth=2.4)
ax.axhline(0, color="#1A1A1A", linewidth=1.2)
# ax.set_title("F24 — Tail-Risk Amplification: TCI(0.05) − TCI(0.50)",
#              fontfamily="Times New Roman", fontweight="bold", fontsize=24)
ax.set_xlabel("Date", fontfamily="Times New Roman",
              fontweight="bold", fontsize=24)
ax.set_ylabel("Amplification (pp)", fontfamily="Times New Roman",
              fontweight="bold", fontsize=24)
ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.8, color="#8C8C8C")
bold_ticks(ax, size=24)
save(fig, "F24_tail_amplification.jpeg")

# =====================================================================
# F25  —  Full-sample average weighted directed network
# =====================================================================
if HAS_NX:
    def build_network(Theta, top_k=3):
        G = nx.DiGraph()
        for i in range(K):
            G.add_node(COLS[i])
        W = Theta.copy().astype(float)
        np.fill_diagonal(W, 0.0)
        for i in range(K):
            idx = np.argsort(W[i])[-top_k:]
            for j in idx:
                if W[i, j] > 0:
                    # edge from j (shock origin) to i (receiver)
                    G.add_edge(COLS[j], COLS[i], weight=float(W[i, j]))
        return G

    def draw_network(G, title, fname):
        fig, ax = plt.subplots(figsize=(8,6))
        pos = nx.circular_layout(G)
        in_str  = dict(G.in_degree(weight="weight"))
        out_str = dict(G.out_degree(weight="weight"))
        node_size = [1800 + 3500 * (in_str[n] + out_str[n])
                     for n in G.nodes()]
        edges = list(G.edges(data=True))
        max_w = max([d["weight"] for _, _, d in edges], default=1.0)
        widths = [1.0 + 7.0 * d["weight"] / max_w for _, _, d in edges]

        nx.draw_networkx_nodes(G, pos, node_size=node_size,
                               node_color="#1F77B4",
                               edgecolors="#1A1A1A",
                               linewidths=2, ax=ax)
        nx.draw_networkx_labels(G, pos, font_family="Times New Roman",
                                font_weight="bold", font_size=13,
                                font_color="white", ax=ax)
        nx.draw_networkx_edges(G, pos, width=widths,
                               edge_color="#4A90E2",
                               arrows=True, arrowsize=22,
                               connectionstyle="arc3,rad=0.15",
                               min_source_margin=28,
                               min_target_margin=28, ax=ax)
        # ax.set_title(title, fontfamily="Times New Roman",
        #              fontweight="bold", fontsize=24)
        ax.set_axis_off()
        save(fig, fname)

    # F25 — full sample average network
    G_avg = build_network(Theta_avg, top_k=3)
    draw_network(G_avg,
                 "F25 — Full-Sample Average Spillover Network",
                 "F25_network_average.jpeg")

    # F26 — 3 snapshots (3 files)
    snaps = [
        ("F26a", "Pre-crisis (2007-06)", pd.Timestamp("2007-06-01")),
        ("F26b", "Crisis (2008-10)",     pd.Timestamp("2008-10-01")),
        ("F26c", "Post-crisis (2012-06)", pd.Timestamp("2012-06-01")),
    ]
    for tag, label, d in snaps:
        idx = dates.get_indexer([d], method="nearest")[0]
        G_snap = build_network(Theta_t[idx], top_k=3)
        draw_network(G_snap,
                     f"{tag} — Network snapshot: {label}",
                     f"{tag}_network.jpeg")
else:
    print("  SKIP F25/F26 (networkx not installed)")

# =====================================================================
# F27  —  Network density over time
# =====================================================================
def network_density_over_time(Theta, threshold=0.05):
    T_ = Theta.shape[0]
    dens = np.zeros(T_)
    for t in range(T_):
        W = Theta[t].copy()
        np.fill_diagonal(W, 0.0)
        n_edges = int((W > threshold).sum())
        dens[t] = n_edges / (K * (K - 1))
    return dens

DENSITY = network_density_over_time(Theta_t, threshold=0.05)

fig, ax = plt.subplots(figsize=(8,6))
shade_recessions(ax)
ax.plot(dates, DENSITY * 100, color="#9467BD", linewidth=2.4)
# ax.set_title("F27 — Network Density over Time",
#              fontfamily="Times New Roman", fontweight="bold", fontsize=24)
ax.set_xlabel("Date", fontfamily="Times New Roman",
              fontweight="bold", fontsize=24)
ax.set_ylabel("Density (%)", fontfamily="Times New Roman",
              fontweight="bold", fontsize=24)
ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.8, color="#8C8C8C")
bold_ticks(ax, size=24)
save(fig, "F27_network_density.jpeg")

# =====================================================================
# F28  —  Node strength over time (3 separate files)
# =====================================================================
NET_df = pd.DataFrame(NET, index=dates, columns=COLS)
multiline_fig(TO_df,
              "F28a — Out-Strength over Time",
              "F28a_out_strength.jpeg", ylabel="Out-strength (%)")
multiline_fig(FROM_df,
              "F28b — In-Strength over Time",
              "F28b_in_strength.jpeg", ylabel="In-strength (%)")
multiline_fig(NET_df,
              "F28c — Net Strength over Time",
              "F28c_net_strength.jpeg", ylabel="Net strength (%)")

# =====================================================================
# F29  —  Centrality measures over time (3 separate files)
# =====================================================================
def centrality_series(Theta, threshold=0.05):
    """Return DataFrames: degree, betweenness, eigenvector (K cols each)."""
    T_ = Theta.shape[0]
    deg = np.zeros((T_, K))
    bet = np.zeros((T_, K))
    eig = np.zeros((T_, K))
    for t in range(T_):
        W = Theta[t].copy()
        np.fill_diagonal(W, 0.0)
        G = nx.DiGraph()
        for i in range(K):
            G.add_node(COLS[i])
        for i in range(K):
            for j in range(K):
                if W[i, j] > threshold:
                    G.add_edge(COLS[j], COLS[i], weight=float(W[i, j]))
        d = nx.degree_centrality(G)
        b = nx.betweenness_centrality(G)
        try:
            e = nx.eigenvector_centrality_numpy(G)
        except Exception:
            e = {n: 0.0 for n in G.nodes()}
        for i, name in enumerate(COLS):
            deg[t, i] = d[name]
            bet[t, i] = b[name]
            eig[t, i] = e.get(name, 0.0)
    return (pd.DataFrame(deg, index=dates, columns=COLS),
            pd.DataFrame(bet, index=dates, columns=COLS),
            pd.DataFrame(eig, index=dates, columns=COLS))

if HAS_NX:
    DEG, BET, EIG = centrality_series(Theta_t, threshold=0.05)
    multiline_fig(DEG, "F29a — Degree Centrality over Time",
                  "F29a_degree_centrality.jpeg", ylabel="Degree centrality")
    multiline_fig(BET, "F29b — Betweenness Centrality over Time",
                  "F29b_betweenness_centrality.jpeg",
                  ylabel="Betweenness centrality")
    multiline_fig(EIG, "F29c — Eigenvector Centrality over Time",
                  "F29c_eigenvector_centrality.jpeg",
                  ylabel="Eigenvector centrality")
else:
    print("  SKIP F29 (networkx not installed)")

print("\nAll F13–F29 figures saved (no subplots, memory-safe).")