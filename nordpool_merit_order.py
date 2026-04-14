"""
nordpool_merit_order.py
=======================
Merit Order & Marginal Pricing Model — Renewable Nord Pool
CAD410086 Energy Economics

Authors: Amalie Fridfeldt Hauge & Andrea Gladhaug

This script implements the methodology described in Section 3:
  3.1  Modeling objectives
  3.2  Unit commitment / merit order dispatch
  3.3  Stochastic renewable generation scenarios
  3.4  Data sources and empirical analysis

Data files (edit freely):
  data/finland_generation.csv   — monthly Finnish price + wind data
  data/plant_parameters.yaml    — capacity, marginal costs, colors

Outputs (saved to output/):
  fig1_merit_order_stack.png
  fig2_supply_curve_shift.png
  fig3_price_distribution.png
  fig4_cannibalization.png
  fig5_stochastic_scenarios.png
  fig6_seasonal_wind.png
  fig7_unit_commitment.png
  fig8_dashboard.png
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import yaml

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def resolve_data_path(filename):
    """Support both ./data/filename and ./filename layouts."""
    candidate_paths = [
        os.path.join(DATA_DIR, filename),
        os.path.join(BASE_DIR, filename),
    ]
    for path in candidate_paths:
        if os.path.exists(path):
            return path
    return candidate_paths[0]

CSV_PATH  = resolve_data_path("finland_generation.csv")
YAML_PATH = resolve_data_path("plant_parameters.yaml")

# ── Global plot style ────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "white",
    "axes.facecolor":    "#f8f9fa",
    "axes.edgecolor":    "#cccccc",
    "axes.labelcolor":   "#333333",
    "axes.titlecolor":   "#111111",
    "axes.titlesize":    13,
    "axes.labelsize":    11,
    "axes.grid":         True,
    "grid.color":        "#e0e0e0",
    "grid.linewidth":    0.7,
    "xtick.color":       "#555555",
    "ytick.color":       "#555555",
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "legend.facecolor":  "white",
    "legend.edgecolor":  "#cccccc",
    "legend.labelcolor": "#333333",
    "legend.fontsize":   9,
    "text.color":        "#333333",
    "figure.titlesize":  15,
    "figure.titleweight":"bold",
    "lines.linewidth":   2.0,
    "patch.edgecolor":   "none",
})

ACCENT = "#0077b6"   # strong blue accent for highlights

# ── Load configuration ────────────────────────────────────────────────────────
def load_config():
    with open(YAML_PATH, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg

# ── Load empirical data ───────────────────────────────────────────────────────
def load_data():
    df = pd.read_csv(CSV_PATH, parse_dates=["date"])
    df["month"]  = df["date"].dt.month
    df["year"]   = df["date"].dt.year
    df["season"] = df["month"].map({
        12: "Winter", 1: "Winter", 2: "Winter",
        3:  "Spring", 4: "Spring", 5: "Spring",
        6:  "Summer", 7: "Summer", 8: "Summer",
        9:  "Autumn", 10:"Autumn", 11:"Autumn",
    })
    return df

# ── Merit order core logic ────────────────────────────────────────────────────
def build_merit_order(plants, renewable_gw, demand_gw):
    """
    Returns dispatched units and market clearing price.
    Wind/solar covers renewable_gw first; residual demand
    is served by conventional plants in merit order.
    """
    residual = max(0.0, demand_gw - renewable_gw)
    dispatched = []
    filled = 0.0
    mcp = 0.0
    marginal_plant = "Renewables"

    for p in plants[1:]:           # skip Wind entry (index 0)
        if filled >= residual:
            break
        used = min(p["capacity_gw"], residual - filled)
        dispatched.append({**p, "dispatched_gw": used})
        filled += used
        mcp = p["marginal_cost_eur_mwh"]
        marginal_plant = p["name"]

    return dispatched, mcp, marginal_plant, residual

def supply_curve_points(plants, renewable_gw):
    """Returns (cumulative_capacity, price) arrays for plotting."""
    x, y = [0], [0]
    cumcap = 0.0
    for p in plants[1:]:
        x.append(cumcap)
        y.append(p["marginal_cost_eur_mwh"])
        cumcap += p["capacity_gw"]
        x.append(cumcap)
        y.append(p["marginal_cost_eur_mwh"])
    # renewable offset shifts the curve left
    x_shifted = [max(0, xi - renewable_gw) for xi in x]
    return np.array(x), np.array(y), np.array(x_shifted)

# ── Figure 1: Merit order bar stack ──────────────────────────────────────────
def plot_merit_order_stack(plants, cfg, df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), sharey=False)
    fig.suptitle("Merit Order Dispatch Stack\nLow / Mid / High Renewable Share",
                 y=1.01)

    demand = cfg["demand_scenarios"]["mid"]
    renewable_shares = [0.15, 0.30, 0.55]
    labels = ["Low renewables\n(15%)", "Mid renewables\n(30%)", "High renewables\n(55%)"]

    for ax, share, label in zip(axes, renewable_shares, labels):
        renewable_gw = share * demand
        dispatched, mcp, mp, residual = build_merit_order(plants, renewable_gw, demand)

        names  = ["Wind & Solar"] + [d["name"] for d in dispatched]
        values = [renewable_gw]   + [d["dispatched_gw"] for d in dispatched]
        colors = [plants[0]["color"]] + [d["color"] for d in dispatched]

        bars = ax.bar(names, values, color=colors, width=0.6, zorder=3)
        ax.axhline(demand, color=ACCENT, lw=1.5, ls="--", label=f"Demand = {demand} GW")
        ax.set_title(label, fontsize=10)
        ax.set_ylabel("GW dispatched")
        ax.set_ylim(0, demand * 1.15)
        ax.tick_params(axis="x", rotation=30)

        # annotate MCP
        ax.text(0.97, 0.97,
                f"MCP: {mcp:.0f} €/MWh\n({mp})",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=8, color=ACCENT,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

        # value labels on bars
        for bar, val in zip(bars, values):
            if val > 0.3:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                        f"{val:.1f}", ha="center", va="bottom", fontsize=7, color="#333333")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig1_merit_order_stack.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {path}")

# ── Figure 2: Supply curve shift ─────────────────────────────────────────────
def plot_supply_curve_shift(plants, cfg):
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("Supply Curve Shift with Increasing Renewable Share")

    demand = cfg["demand_scenarios"]["mid"]
    scenarios = cfg["renewable_scenarios"]
    cmap = plt.cm.cool
    colors = [cmap(i / (len(scenarios) - 1)) for i in range(len(scenarios))]

    for share, col in zip(scenarios, colors):
        renewable_gw = (share / 100) * demand
        x_orig, y, x_shift = supply_curve_points(plants, renewable_gw)
        ax.step(x_shift, y, where="post", color=col, alpha=0.85, lw=1.8,
                label=f"{share}% renewables")

    # demand line
    ax.axvline(demand, color=ACCENT, lw=2, ls="--", label=f"Demand = {demand} GW")
    ax.set_xlabel("Cumulative capacity (GW)")
    ax.set_ylabel("Marginal cost (€/MWh)")
    ax.set_xlim(0, demand * 1.3)
    ax.set_ylim(-5, 140)

    # technology cost bands
    for p in plants[1:]:
        ax.axhline(p["marginal_cost_eur_mwh"], color=p["color"],
                   lw=0.6, ls=":", alpha=0.4)
        ax.text(demand * 1.25, p["marginal_cost_eur_mwh"],
                p["name"].split(" ")[0], fontsize=7,
                color=p["color"], va="center")

    ax.legend(loc="upper left", ncol=2, fontsize=8)
    ax.set_title("Arrow of shift → lower MCP as renewables grow", fontsize=10,
                 color="#8892b0")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig2_supply_curve_shift.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {path}")

# ── Figure 3: Empirical price distribution ───────────────────────────────────
def plot_price_distribution(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Empirical Wholesale Price Distribution (Finland 2024–2025)")

    prices = df["price_eur_mwh"].values

    # Histogram
    ax = axes[0]
    ax.hist(prices, bins=14, color=ACCENT, alpha=0.75, edgecolor="#0f1117", zorder=3)
    ax.axvline(np.mean(prices), color="#e74c3c", lw=2, ls="--",
               label=f"Mean: {np.mean(prices):.1f} €/MWh")
    ax.axvline(np.median(prices), color="#f39c12", lw=2, ls="--",
               label=f"Median: {np.median(prices):.1f} €/MWh")
    ax.set_xlabel("Price (€/MWh)")
    ax.set_ylabel("Frequency")
    ax.set_title("Price histogram")
    ax.legend()

    # Price duration curve
    ax = axes[1]
    sorted_prices = np.sort(prices)[::-1]
    pct = np.linspace(0, 100, len(sorted_prices))
    ax.fill_between(pct, sorted_prices, alpha=0.3, color=ACCENT)
    ax.plot(pct, sorted_prices, color=ACCENT, lw=2)
    ax.set_xlabel("% of months")
    ax.set_ylabel("Price (€/MWh)")
    ax.set_title("Price duration curve")
    ax.axhline(np.mean(prices), color="#e74c3c", lw=1.5, ls="--",
               label=f"Mean {np.mean(prices):.1f}")
    ax.legend()

    # Price by season
    ax = axes[2]
    season_order = ["Winter", "Spring", "Summer", "Autumn"]
    season_colors = ["#3498db", "#2ecc71", "#f39c12", "#e74c3c"]
    for s, c in zip(season_order, season_colors):
        sdf = df[df["season"] == s]["price_eur_mwh"]
        if len(sdf):
            ax.scatter([s]*len(sdf), sdf, color=c, alpha=0.7, s=60, zorder=3)
            ax.plot([s, s],
                    [sdf.min(), sdf.max()],
                    color=c, lw=2, alpha=0.5)
            ax.scatter([s], [sdf.mean()], color=c, s=120,
                       marker="D", zorder=5, edgecolors="white", lw=1)
    ax.set_xlabel("Season")
    ax.set_ylabel("Price (€/MWh)")
    ax.set_title("Price by season (◆ = mean)")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig3_price_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {path}")

# ── Figure 4: Cannibalization effect ─────────────────────────────────────────
def plot_cannibalization(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Cannibalization Effect: Wind Share vs. Price")

    # Scatter: wind share vs price
    ax = axes[0]
    sc = ax.scatter(df["wind_share_pct"], df["price_eur_mwh"],
                    c=df["month"], cmap="twilight", s=80, zorder=3,
                    edgecolors="#0f1117", lw=0.5)
    # regression line
    x = df["wind_share_pct"].values
    y = df["price_eur_mwh"].values
    m, b = np.polyfit(x, y, 1)
    xfit = np.linspace(x.min(), x.max(), 100)
    ax.plot(xfit, m*xfit + b, color=ACCENT, lw=2, ls="--",
            label=f"Trend: {m:.2f}x + {b:.1f}")
    ax.set_xlabel("Wind share of total generation (%)")
    ax.set_ylabel("Average wholesale price (€/MWh)")
    ax.set_title("Higher wind share → lower price")
    ax.legend()
    cb = plt.colorbar(sc, ax=ax)
    cb.set_label("Month", color="#c8cde8")
    cb.ax.yaxis.set_tick_params(color="#c8cde8")

    # Revenue erosion: captured price vs average price
    ax = axes[1]
    # Captured price proxy: weight monthly price by wind share
    total_wind   = df["wind_twh"].sum()
    captured_px  = (df["price_eur_mwh"] * df["wind_twh"]).sum() / total_wind
    avg_px       = df["price_eur_mwh"].mean()
    erosion_pct  = (avg_px - captured_px) / avg_px * 100

    categories  = ["Average market price", "Wind captured price"]
    values_bar  = [avg_px, captured_px]
    bar_colors  = [ACCENT, "#e74c3c"]
    bars = ax.bar(categories, values_bar, color=bar_colors,
                  width=0.45, zorder=3)
    for bar, val in zip(bars, values_bar):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.5,
                f"{val:.1f} €/MWh",
                ha="center", va="bottom", fontsize=10, color="#333333")

    ax.annotate("", xy=(1, captured_px), xytext=(1, avg_px),
                arrowprops=dict(arrowstyle="<->", color="#f39c12", lw=2))
    ax.text(1.08, (avg_px + captured_px)/2,
            f"−{erosion_pct:.1f}%\nrevenue\nerosion",
            ha="left", va="center", color="#f39c12", fontsize=9)
    ax.set_ylabel("Price (€/MWh)")
    ax.set_title("Captured price vs. average market price")
    ax.set_ylim(0, avg_px * 1.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig4_cannibalization.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {path}")

# ── Figure 5: Stochastic scenarios ───────────────────────────────────────────
def plot_stochastic_scenarios(plants, cfg, df):
    """
    Simulate MCP across low/mid/high demand × low/mid/high wind scenarios.
    Uses empirical wind share distribution from data to set scenario bounds.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    fig.suptitle("Stochastic Renewable Scenarios × Demand Levels\n"
                 "(Market Clearing Price outcomes)")

    # Empirical wind scenario bounds from data
    p10 = df["wind_share_pct"].quantile(0.10) / 100
    p50 = df["wind_share_pct"].quantile(0.50) / 100
    p90 = df["wind_share_pct"].quantile(0.90) / 100
    wind_scenarios   = [p10, p50, p90]
    wind_labels      = [f"Low wind\n(p10={p10*100:.0f}%)",
                        f"Mid wind\n(p50={p50*100:.0f}%)",
                        f"High wind\n(p90={p90*100:.0f}%)"]
    wind_colors      = ["#e74c3c", "#f39c12", "#2ecc71"]
    demand_values    = [cfg["demand_scenarios"]["low"],
                        cfg["demand_scenarios"]["mid"],
                        cfg["demand_scenarios"]["high"]]
    demand_labels    = ["Low demand\n(6 GW)", "Mid demand\n(9 GW)", "High demand\n(13 GW)"]

    for ax, demand, dl in zip(axes, demand_values, demand_labels):
        mcps = []
        mps  = []
        for ws in wind_scenarios:
            ren_gw = ws * demand
            _, mcp, mp, _ = build_merit_order(plants, ren_gw, demand)
            mcps.append(mcp)
            mps.append(mp)

        bars = ax.bar(wind_labels, mcps, color=wind_colors,
                      width=0.5, zorder=3)
        ax.set_title(dl)
        ax.set_ylabel("Market Clearing Price (€/MWh)")
        ax.set_ylim(0, 135)

        for bar, mcp, mp in zip(bars, mcps, mps):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 1.5,
                    f"{mcp:.0f}\n({mp.split()[0]})",
                    ha="center", va="bottom", fontsize=8, color="#333333")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig5_stochastic_scenarios.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {path}")

# ── Figure 6: Seasonal wind profile ──────────────────────────────────────────
def plot_seasonal_wind(df):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("Seasonal Wind Production Profile (Finland 2024–2025)\n"
                 "Consistent with Holttinen (2005): higher production in winter")
    axes = axes.flatten()

    season_order  = ["Winter", "Spring", "Summer", "Autumn"]
    season_colors = ["#3498db", "#2ecc71", "#f39c12", "#e74c3c"]

    for ax, season, col in zip(axes, season_order, season_colors):
        sdf = df[df["season"] == season].copy()
        sdf = sdf.sort_values("date")
        ax.fill_between(range(len(sdf)), sdf["wind_share_pct"],
                        alpha=0.25, color=col)
        ax.plot(range(len(sdf)), sdf["wind_share_pct"],
                color=col, lw=2.5, marker="o", ms=6, zorder=3)
        ax.set_title(f"{season}  |  mean = {sdf['wind_share_pct'].mean():.1f}%  "
                     f"|  range = {sdf['wind_share_pct'].min():.1f}–"
                     f"{sdf['wind_share_pct'].max():.1f}%")
        ax.set_ylabel("Wind share (%)")
        ax.set_xticks(range(len(sdf)))
        ax.set_xticklabels([d.strftime("%b %Y") for d in sdf["date"]], rotation=35, fontsize=8)
        ax.set_ylim(0, 40)
        ax.axhline(sdf["wind_share_pct"].mean(), color=col, lw=1.2, ls="--", alpha=0.6)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig6_seasonal_wind.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {path}")

# ── Figure 7: Simplified unit commitment timeline ────────────────────────────
def plot_unit_commitment(plants, cfg, df):
    """
    Simulate hourly dispatch over 24h for three wind scenarios,
    showing how the dispatch stack changes hour by hour.
    """
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    fig.suptitle("Simulated 24h Unit Commitment\n"
                 "Low / Mid / High Wind Day")

    # Synthetic demand profile (typical Nordic daily shape)
    hours    = np.arange(24)
    demand_h = (9.0 + 2.5*np.sin(np.pi*(hours - 6)/12)
                    + 1.0*np.cos(np.pi*(hours)/12))

    p10 = df["wind_share_pct"].quantile(0.10) / 100
    p50 = df["wind_share_pct"].quantile(0.50) / 100
    p90 = df["wind_share_pct"].quantile(0.90) / 100

    wind_cases  = [p10, p50, p90]
    case_labels = ["Low wind day", "Mid wind day", "High wind day"]
    case_colors = ["#e74c3c", "#f39c12", "#2ecc71"]

    for ax, ws, label, wcol in zip(axes, wind_cases, case_labels, case_colors):
        # wind follows demand shape with some noise
        np.random.seed(42)
        wind_h = ws * demand_h * (1 + 0.15*np.random.randn(24))
        wind_h = np.clip(wind_h, 0, None)

        mcp_series = []
        stacks = {p["name"]: [] for p in plants[1:]}
        stacks["Wind & Solar"] = []

        for h in range(24):
            dispatched, mcp, mp, residual = build_merit_order(
                plants, wind_h[h], demand_h[h])
            mcp_series.append(mcp)
            stacks["Wind & Solar"].append(wind_h[h])
            dispatched_names = {d["name"]: d["dispatched_gw"] for d in dispatched}
            for p in plants[1:]:
                stacks[p["name"]].append(dispatched_names.get(p["name"], 0.0))

        # Stacked area
        bottom = np.zeros(24)
        all_plants = [plants[0]] + plants[1:]
        for p in all_plants:
            vals = np.array(stacks[p["name"]])
            ax.fill_between(hours, bottom, bottom + vals,
                            color=p["color"], alpha=0.8,
                            label=p["name"], step="mid")
            bottom += vals

        # Demand line
        ax.step(hours, demand_h, where="mid",
                color=ACCENT, lw=2.5, ls="--", label="Demand")

        # MCP on twin axis
        ax2 = ax.twinx()
        ax2.plot(hours, mcp_series, color="#333333", lw=1.8,
                 marker=".", ms=5, alpha=0.9, label="MCP")
        ax2.set_ylabel("MCP (€/MWh)", color="#333333", fontsize=9)
        ax2.tick_params(axis="y", colors="#333333", labelsize=8)
        ax2.set_ylim(0, 140)
        ax2.spines["right"].set_edgecolor("#2e3250")

        ax.set_title(f"{label}  (wind share ≈ {ws*100:.0f}%)",
                     color=wcol, fontsize=11)
        ax.set_ylabel("GW dispatched")
        ax.set_ylim(0, 16)

        if ax == axes[0]:
            handles = ([mpatches.Patch(color=p["color"], label=p["name"])
                        for p in all_plants] +
                       [Line2D([0],[0], color=ACCENT, ls="--", label="Demand"),
                        Line2D([0],[0], color="#333333",  label="MCP (right)")])
            ax.legend(handles=handles, loc="upper left",
                      ncol=3, fontsize=7)

    axes[-1].set_xlabel("Hour of day")
    axes[-1].set_xticks(range(0, 24, 2))
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig7_unit_commitment.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {path}")

# ── Figure 8: Summary dashboard ──────────────────────────────────────────────
def plot_dashboard(plants, cfg, df):
    fig = plt.figure(figsize=(18, 11))
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(3, 4, figure=fig,
                           hspace=0.55, wspace=0.4)
    fig.suptitle("Merit Order & Marginal Pricing — Nordic Renewable System Dashboard\n"
                 "Finland 2024–2025  |  CAD410086 Energy Economics",
                 fontsize=14, y=1.01)

    # ── Panel A: Wind share time series ──────────────────────────
    ax_a = fig.add_subplot(gs[0, :2])
    df_s = df.sort_values("date")
    ax_a.fill_between(df_s["date"], df_s["wind_share_pct"],
                      alpha=0.2, color="#2ecc71")
    ax_a.plot(df_s["date"], df_s["wind_share_pct"],
              color="#2ecc71", lw=2, marker="o", ms=4)
    ax_a.set_title("A — Wind share of generation (%)")
    ax_a.set_ylabel("%")
    ax_a.set_ylim(0, 40)
    ax_a.tick_params(axis="x", rotation=30)

    # ── Panel B: Price time series ────────────────────────────────
    ax_b = fig.add_subplot(gs[0, 2:])
    ax_b.fill_between(df_s["date"], df_s["price_eur_mwh"],
                      alpha=0.2, color=ACCENT)
    ax_b.plot(df_s["date"], df_s["price_eur_mwh"],
              color=ACCENT, lw=2, marker="o", ms=4)
    ax_b.set_title("B — Monthly avg. wholesale price (€/MWh)")
    ax_b.set_ylabel("€/MWh")
    ax_b.tick_params(axis="x", rotation=30)

    # ── Panel C: MCP vs renewable share (model) ───────────────────
    ax_c = fig.add_subplot(gs[1, :2])
    demand_mid = cfg["demand_scenarios"]["mid"]
    shares  = np.linspace(5, 70, 60)
    mcps    = []
    mplants = []
    for s in shares:
        ren = (s/100) * demand_mid
        _, mcp, mp, _ = build_merit_order(plants, ren, demand_mid)
        mcps.append(mcp)
        mplants.append(mp)
    ax_c.plot(shares, mcps, color="#e74c3c", lw=2.5)
    ax_c.fill_between(shares, mcps, alpha=0.15, color="#e74c3c")
    ax_c.set_title("C — Model: MCP vs Renewable Share (demand = 9 GW)")
    ax_c.set_xlabel("Renewable share (%)")
    ax_c.set_ylabel("MCP (€/MWh)")
    for p in plants[1:]:
        ax_c.axhline(p["marginal_cost_eur_mwh"], color=p["color"],
                     lw=0.8, ls=":", alpha=0.5)
        ax_c.text(68, p["marginal_cost_eur_mwh"],
                  p["name"].split()[0], fontsize=7,
                  color=p["color"], va="center")

    # ── Panel D: Wind vs price scatter ───────────────────────────
    ax_d = fig.add_subplot(gs[1, 2:])
    sc = ax_d.scatter(df["wind_share_pct"], df["price_eur_mwh"],
                      c=df["month"], cmap="plasma", s=70, zorder=3,
                      edgecolors="#0f1117", lw=0.5)
    xp = df["wind_share_pct"].values
    yp = df["price_eur_mwh"].values
    m, b = np.polyfit(xp, yp, 1)
    xfit = np.linspace(xp.min(), xp.max(), 80)
    ax_d.plot(xfit, m*xfit+b, color=ACCENT, lw=2, ls="--")
    ax_d.set_title("D — Empirical: Wind share vs. Price")
    ax_d.set_xlabel("Wind share (%)")
    ax_d.set_ylabel("€/MWh")
    plt.colorbar(sc, ax=ax_d).set_label("Month")

    # ── Panel E: Seasonal box-style plot ─────────────────────────
    ax_e = fig.add_subplot(gs[2, :2])
    season_order  = ["Winter", "Spring", "Summer", "Autumn"]
    season_colors = ["#3498db", "#2ecc71", "#f39c12", "#e74c3c"]
    for i, (s, c) in enumerate(zip(season_order, season_colors)):
        sdf = df[df["season"] == s]
        ax_e.bar(i, sdf["wind_share_pct"].mean(), color=c,
                 alpha=0.75, width=0.6, zorder=3,
                 label=s)
        ax_e.errorbar(i, sdf["wind_share_pct"].mean(),
                      yerr=sdf["wind_share_pct"].std(),
                      fmt="none", color="white", capsize=5, lw=1.8)
    ax_e.set_xticks(range(4))
    ax_e.set_xticklabels(season_order)
    ax_e.set_title("E — Seasonal avg. wind share (± 1 std dev)")
    ax_e.set_ylabel("Wind share (%)")
    ax_e.set_ylim(0, 40)

    # ── Panel F: Cannibalization summary metrics ──────────────────
    ax_f = fig.add_subplot(gs[2, 2:])
    avg_px = df["price_eur_mwh"].mean()
    capt   = (df["price_eur_mwh"] * df["wind_twh"]).sum() / df["wind_twh"].sum()
    erode  = (avg_px - capt) / avg_px * 100

    metrics = {
        "Avg market\nprice": avg_px,
        "Wind captured\nprice": capt,
        "Max price\nobserved": df["price_eur_mwh"].max(),
        "Min price\nobserved": df["price_eur_mwh"].min(),
    }
    metric_colors = [ACCENT, "#e74c3c", "#f39c12", "#3498db"]
    bars = ax_f.bar(list(metrics.keys()), list(metrics.values()),
                    color=metric_colors, width=0.55, zorder=3)
    for bar, val in zip(bars, metrics.values()):
        ax_f.text(bar.get_x() + bar.get_width()/2,
                  bar.get_height() + 0.8,
                  f"{val:.1f}", ha="center", va="bottom",
                  fontsize=9, color="#333333")
    ax_f.set_title(f"F — Key price metrics  |  Revenue erosion: {erode:.1f}%")
    ax_f.set_ylabel("€/MWh")

    path = os.path.join(OUTPUT_DIR, "fig8_dashboard.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {path}")

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Nord Pool Merit Order Model — CAD410086")
    print("=" * 60)

    print("\n[1/3] Loading data and configuration...")
    cfg    = load_config()
    df     = load_data()
    plants = cfg["plants"]

    # Set wind capacity dynamically from average wind production
    avg_wind_gw = (df["wind_twh"].mean() / 730)  # monthly TWh → avg GW
    plants[0]["capacity_gw"] = round(avg_wind_gw * 1.5, 1)  # installed > avg production
    print(f"      Wind installed capacity set to {plants[0]['capacity_gw']:.1f} GW "
          f"(based on observed avg generation)")
    print(f"      Loaded {len(df)} months of data: "
          f"{df['date'].min().strftime('%b %Y')} – {df['date'].max().strftime('%b %Y')}")
    print(f"      Price range: {df['price_eur_mwh'].min():.1f} – "
          f"{df['price_eur_mwh'].max():.1f} €/MWh")
    print(f"      Wind share range: {df['wind_share_pct'].min():.1f} – "
          f"{df['wind_share_pct'].max():.1f}%")

    print("\n[2/3] Running model and generating figures...")
    plot_merit_order_stack(plants, cfg, df)
    plot_supply_curve_shift(plants, cfg)
    plot_price_distribution(df)
    plot_cannibalization(df)
    plot_stochastic_scenarios(plants, cfg, df)
    plot_seasonal_wind(df)
    plot_unit_commitment(plants, cfg, df)
    plot_dashboard(plants, cfg, df)

    print("\n[3/3] Summary statistics")
    print("-" * 45)
    avg_px = df["price_eur_mwh"].mean()
    capt   = (df["price_eur_mwh"] * df["wind_twh"]).sum() / df["wind_twh"].sum()
    print(f"  Average market price:     {avg_px:.2f} €/MWh")
    print(f"  Wind captured price:      {capt:.2f} €/MWh")
    print(f"  Revenue erosion:          {(avg_px-capt)/avg_px*100:.1f}%")
    print(f"  Avg wind share:           {df['wind_share_pct'].mean():.1f}%")
    print(f"  Price–wind correlation:   "
          f"{df['price_eur_mwh'].corr(df['wind_share_pct']):.3f}")
    print("-" * 45)
    print(f"\n  All figures saved to: {OUTPUT_DIR}/")
    print("=" * 60)

if __name__ == "__main__":
    main()