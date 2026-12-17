# ===========================================================
# eda.py
# Purpose: Exploratory data analysis (Objective 3). Produces the
# report figures describing the cleaned dataset.
# Run this AFTER preprocess.py (it reads vehicle_data_cleaned.csv).
#
# Produces (in figures/):
#   fig_eda_class_distribution.png
#   fig_eda_feature_distributions.png
#   fig_eda_correlation_heatmap.png
#   fig_eda_flag_rate_mileage.png
#   fig_eda_flag_rate_service.png
# and (in results/):
#   class_means.csv, correlations_with_flag.csv
# ===========================================================

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import os
from preprocess import TARGET_COL, LEAKAGE_COLS

# The three-level label (Normal / Warning / Critical)
LABEL_COL = LEAKAGE_COLS[0]

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

df = pd.read_csv("vehicle_data_cleaned.csv")
features = [c for c in df.columns if c not in (TARGET_COL, LABEL_COL)]

# Colour-blind-safe pair (Okabe-Ito): blue = Normal, vermilion = Maintenance
C_NORMAL, C_MAINT = "#0072B2", "#D55E00"
INK, MUTED, GRID = "#1F2937", "#6B7280", "#E5E7EB"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 100, "savefig.dpi": 200,
    "savefig.bbox": "tight", "legend.frameon": False,
})

# ---------------------------------------------------------
# 1. Class distribution (binary flag and three-level condition)
# ---------------------------------------------------------
from matplotlib.ticker import FuncFormatter
thousands = FuncFormatter(lambda v, _: f"{int(v):,}")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))

order3 = ["Normal", "Warning", "Critical"]
counts3 = df[LABEL_COL].value_counts().reindex(order3)
colors3 = [C_NORMAL, "#E69F00", C_MAINT]
bars = axes[0].bar(order3, counts3.values, color=colors3, width=0.6)
axes[0].set_title("Engine Condition (3 classes)")
axes[0].set_ylabel("Number of records")
axes[0].grid(axis="x", visible=False)
for b, v in zip(bars, counts3.values):
    axes[0].text(b.get_x() + b.get_width() / 2, v + 200,
                 f"{v:,}\n({v / len(df):.0%})", ha="center", va="bottom",
                 color=INK, fontsize=9)
axes[0].set_ylim(0, counts3.max() * 1.22)

counts2 = df[TARGET_COL].value_counts().sort_index()
bars = axes[1].bar(["Normal (0)", "Maintenance (1)"], counts2.values,
                   color=[C_NORMAL, C_MAINT], width=0.6)
axes[1].set_title("Maintenance Flag (binary target)")
axes[1].grid(axis="x", visible=False)
for b, v in zip(bars, counts2.values):
    axes[1].text(b.get_x() + b.get_width() / 2, v + 200,
                 f"{v:,}\n({v / len(df):.0%})", ha="center", va="bottom",
                 color=INK, fontsize=9)
axes[1].set_ylim(0, counts2.max() * 1.22)
for a in axes:
    a.yaxis.set_major_formatter(thousands)
fig.tight_layout()
fig.savefig("figures/fig_eda_class_distribution.png")
plt.close(fig)

# ---------------------------------------------------------
# 2. Feature distributions split by class (14 small multiples)
# ---------------------------------------------------------
fig, axes = plt.subplots(4, 4, figsize=(13, 10))
for ax, col in zip(axes.ravel(), features):
    lo, hi = df[col].quantile([0.005, 0.995])
    bins = np.linspace(lo, hi, 36)
    for flag, colour in ((0, C_NORMAL), (1, C_MAINT)):
        # Values outside [lo, hi] are simply left out of the plot (not
        # clipped), so no artificial spike appears at the range edges.
        sub = df.loc[(df[TARGET_COL] == flag) & df[col].between(lo, hi), col]
        ax.hist(sub, bins=bins, density=True, alpha=0.55, color=colour,
                linewidth=0)
    ax.set_title(col, fontsize=10)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
for ax in axes.ravel()[len(features):]:
    ax.axis("off")
handles = [plt.Rectangle((0, 0), 1, 1, color=C_NORMAL, alpha=0.7),
           plt.Rectangle((0, 0), 1, 1, color=C_MAINT, alpha=0.7)]
axes.ravel()[-1].legend(handles, ["Normal (0)", "Maintenance (1)"],
                        loc="center", fontsize=11)
fig.suptitle("Feature distributions by maintenance class "
             "(density, 0.5-99.5 percentile range)", y=1.0, fontweight="bold")
fig.tight_layout()
fig.savefig("figures/fig_eda_feature_distributions.png")
plt.close(fig)

# ---------------------------------------------------------
# 3. Correlation heatmap (features + flag)
# ---------------------------------------------------------
corr = df[features + [TARGET_COL]].corr()
fig, ax = plt.subplots(figsize=(10, 8.4))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, cmap=sns.diverging_palette(240, 30, as_cmap=True,
            center="light"), vmin=-1, vmax=1, center=0, annot=True, fmt=".2f",
            annot_kws={"size": 7}, linewidths=0.5, linecolor="white",
            cbar_kws={"label": "Pearson correlation", "shrink": 0.8}, ax=ax)
ax.set_title("Correlation matrix of operational features and Maintenance Flag")
ax.grid(False)
fig.savefig("figures/fig_eda_correlation_heatmap.png")
plt.close(fig)

corr[TARGET_COL].drop(TARGET_COL).sort_values().round(3).to_csv(
    "results/correlations_with_flag.csv", header=["correlation_with_flag"])

# ---------------------------------------------------------
# 4. Flag rate by mileage band and by km-since-service band
# ---------------------------------------------------------
def rate_plot(col, edges, labels, title, xlabel, path):
    band = pd.cut(df[col], edges, labels=labels, include_lowest=True)
    g = df.groupby(band, observed=True)[TARGET_COL].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    bars = ax.bar(g.index.astype(str), g["mean"] * 100, color=C_MAINT, width=0.62)
    ax.axhline(df[TARGET_COL].mean() * 100, color=MUTED, linestyle="--",
               linewidth=1)
    # Label sits in the right margin, outside the plot, so it cannot
    # collide with bars or their value labels.
    ax.annotate("overall\nrate 30%", xy=(1.01, df[TARGET_COL].mean() * 100),
                xycoords=("axes fraction", "data"), ha="left", va="center",
                color=MUTED, fontsize=9)
    for b, (m, n) in zip(bars, zip(g["mean"], g["size"])):
        ax.text(b.get_x() + b.get_width() / 2, m * 100 + 1.5,
                f"{m:.0%}\n(n={n:,})", ha="center", va="bottom",
                color=INK, fontsize=8.5, zorder=5,
                bbox=dict(fc="white", ec="none", pad=1.2))
    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Share of vehicles flagged for maintenance (%)")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    fig.savefig(path)
    plt.close(fig)
    return g

g_m = rate_plot("Mileage", [0, 50e3, 100e3, 150e3, 200e3, 300e3],
                ["0-50k", "50-100k", "100-150k", "150-200k", "200k+"],
                "Maintenance rate rises steeply with mileage",
                "Odometer mileage (km)", "figures/fig_eda_flag_rate_mileage.png")
g_s = rate_plot("KM Since Service", [0, 5e3, 10e3, 15e3, 20e3, 50e3],
                ["0-5k", "5-10k", "10-15k", "15-20k", "20k+"],
                "Maintenance rate by distance since last service",
                "Distance since last service (km)",
                "figures/fig_eda_flag_rate_service.png")

# ---------------------------------------------------------
# 5. Class-mean table (counterpart of the interim class-mean analysis)
# ---------------------------------------------------------
means = df.groupby(LABEL_COL)[features].mean().T[order3]
means["Maintenance (Warning+Critical)"] = df[df[TARGET_COL] == 1][features].mean()
means.round(2).to_csv("results/class_means.csv")

print("Mileage bands:\n", g_m.round(3))
print("\nService bands:\n", g_s.round(3))
print("\nCorrelation with flag:\n", pd.read_csv(
    "results/correlations_with_flag.csv", index_col=0))
