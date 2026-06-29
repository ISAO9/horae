# Copyright (c) 2026 Isao Kurosawa. Released under the MIT License (see LICENSE).
# SPDX-License-Identifier: MIT

"""
================================================================================
[2026-03-17] src/10_integrated_bias_dashboard.py

Purpose:
    Produce a single publication-quality multi-panel figure that integrates:

    Panel A (top-left, large):
        National spatial bias contour map — FULL PERIOD AVERAGE
        (replicates the national contour-map logic)

    Panel B (top-right):
        National spatial bias contour map — 2024-01 NOTO EQ MONTH snapshot
        Side-by-side with Panel A to highlight the earthquake anomaly spatially

    Panel C (bottom, full width):
        Regional monthly trend time-series (Hokuriku-Tohoku)
        (replicates 05_seasonal_bias_trends.py logic)
        — with vertical annotation linking to the maps above

    Output: PDF/10_integrated_bias_dashboard.pdf

Script relations:
    - Combines logic from scripts 52, 54, and 55
    - Station normalization identical to scripts 52 / 54 / 55
================================================================================
"""

import os
import shutil
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.patches as mpatches
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.interpolate import griddata
from pathlib import Path

warnings.filterwarnings("ignore")

# ==========================================
# Path configuration
# ==========================================
PROJECT_ROOT     = Path(__file__).resolve().parent.parent
CSV_DIR          = PROJECT_ROOT / "data" / "hazard_analysis" / "monthly_results"
STATION_LIST_CSV = PROJECT_ROOT / "data" / "hazard_analysis" / "station_list.csv"
SNAPSHOT_CSV     = PROJECT_ROOT / "data" / "hazard_analysis" / "snapshot_56_temp.csv"
OUTPUT_DIR       = PROJECT_ROOT / "PDF"

# ==========================================
# Analysis parameters
# ==========================================
START_MONTH    = "2023-04"
END_MONTH      = "2025-10"
NOTO_MONTH     = "2024-01"   # Special snapshot month

# Japan extent
LON_MIN, LON_MAX = 128.0, 146.0
LAT_MIN, LAT_MAX = 30.0,  46.0
GRID_RES = 250

# Colorbar
BIAS_VMIN = -0.4
BIAS_VMAX  =  0.4
CMAP       = "RdBu_r"
CONTOUR_LEVELS = np.linspace(BIAS_VMIN, BIAS_VMAX, 21)

# Regional subset (Hokuriku-Tohoku) — Panel C
REG_LAT  = (36.0, 41.0)
REG_LON  = (136.0, 142.0)
REG_NAME = "Hokuriku_Tohoku_Selected"

NOTABLE_EVENTS = {"2024-01": "2024 Noto EQ\n(Mw 7.5)"}
# ==========================================


# ──────────────────────────────────────────
# Shared helpers (same as scripts 52/54/55)
# ──────────────────────────────────────────

def load_station_list() -> pd.DataFrame:
    if not STATION_LIST_CSV.exists():
        raise FileNotFoundError(f"Station list not found: {STATION_LIST_CSV}")
    shutil.copy2(STATION_LIST_CSV, SNAPSHOT_CSV)
    df = pd.read_csv(SNAPSHOT_CSV)
    df['station'] = df['name'].apply(
        lambda x: x.split('.')[-1] if '.' in str(x) else str(x))
    return df


def get_target_files() -> list:
    return [f for f in sorted(CSV_DIR.glob("20*.csv"))
            if START_MONTH <= f.stem <= END_MONTH]


def load_and_merge(csv_path: Path, st_list: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = pd.merge(df, st_list[['station', 'latitude', 'longitude']],
                  on='station', how='inner')
    if df.empty:
        return pd.DataFrame()
    df['bias'] = df['actual'] - df['pred']
    return df


def interpolate_to_grid(plot_df: pd.DataFrame):
    grid_x, grid_y = np.mgrid[
        LON_MIN:LON_MAX:complex(0, GRID_RES),
        LAT_MIN:LAT_MAX:complex(0, GRID_RES)
    ]
    pts = plot_df[['longitude', 'latitude']].values
    vals = plot_df['mean_bias'].values
    try:
        gz = griddata(pts, vals, (grid_x, grid_y), method='cubic')
    except Exception:
        gz = griddata(pts, vals, (grid_x, grid_y), method='linear')
    return grid_x, grid_y, gz


def aggregate_station_bias(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby('station')
              .agg(latitude=('latitude', 'first'),
                   longitude=('longitude', 'first'),
                   mean_bias=('bias', 'mean'),
                   record_count=('bias', 'count'))
              .reset_index())


# ──────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────

def load_all_data(files, st_list):
    """
    Returns:
      all_station_df  : per-station full-period mean bias (for Panel A)
      noto_station_df : per-station Noto month bias (for Panel B)
      monthly_summary : list of dicts for Panel C time-series
    """
    all_rows   = []
    noto_df    = pd.DataFrame()
    monthly_summary = []

    print(f"[10] Loading {len(files)} months...")
    for f in files:
        month = f.stem
        df = load_and_merge(f, st_list)
        if df.empty:
            continue

        all_rows.append(df)

        if month == NOTO_MONTH:
            noto_df = aggregate_station_bias(df)
            print(f"  [Noto snapshot] {month}: {len(noto_df)} stations")

        # Regional filter for Panel C
        mask = ((df['latitude']  >= REG_LAT[0]) & (df['latitude']  <= REG_LAT[1]) &
                (df['longitude'] >= REG_LON[0]) & (df['longitude'] <= REG_LON[1]))
        dr = df[mask].copy()
        if not dr.empty:
            monthly_summary.append({
                'month':        month,
                'mean_bias':    dr['bias'].mean(),
                'std_bias':     dr['bias'].std(),
                'median_bias':  dr['bias'].median(),
                'event_count':  dr['event_id'].nunique(),
                'record_count': len(dr),
            })
            print(f"  [ok] {month}: {len(dr):,} regional records, "
                  f"bias={dr['bias'].mean():.4f}")
        else:
            print(f"  [skip] {month}: 0 regional records.")

    if not all_rows:
        raise ValueError("No data loaded. Check CSV_DIR and station list.")

    all_df = pd.concat(all_rows, ignore_index=True)
    all_station_df = aggregate_station_bias(all_df)
    summary_df = pd.DataFrame(monthly_summary).sort_values('month').reset_index(drop=True)

    print(f"[10] Full-period: {len(all_station_df)} stations, "
          f"{len(all_df):,} records total")
    return all_station_df, noto_df, summary_df


# ──────────────────────────────────────────
# Map panel drawer
# ──────────────────────────────────────────

def draw_map_panel(ax, plot_df: pd.DataFrame, title: str,
                   show_region_box: bool = True,
                   show_noto_star: bool = False) -> object:
    """
    Draw a contour map panel on the given Cartopy axes.
    Returns the contourf object for colorbar creation.
    """
    ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN,     facecolor='#d6eaf8', zorder=1)
    ax.add_feature(cfeature.LAND,      facecolor='#f0ede8', zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.7, edgecolor='#444', zorder=4)
    ax.add_feature(cfeature.LAKES,     alpha=0.4, zorder=4)
    ax.gridlines(draw_labels=True, linewidth=0.3, color='gray',
                 alpha=0.5, linestyle='--',
                 xlocs=range(128, 148, 4), ylocs=range(30, 47, 4))

    grid_x, grid_y, grid_z = interpolate_to_grid(plot_df)

    cf = ax.contourf(
        grid_x, grid_y, grid_z,
        levels=CONTOUR_LEVELS, cmap=CMAP,
        vmin=BIAS_VMIN, vmax=BIAS_VMAX,
        extend='both', transform=ccrs.PlateCarree(), zorder=2, alpha=0.80
    )
    ax.contour(
        grid_x, grid_y, grid_z,
        levels=CONTOUR_LEVELS[::4],
        colors='k', linewidths=0.2, alpha=0.20,
        transform=ccrs.PlateCarree(), zorder=3
    )

    # Station scatter
    sizes = np.clip(plot_df['record_count'] / plot_df['record_count'].max() * 30, 1, 30)
    ax.scatter(plot_df['longitude'], plot_df['latitude'],
               c='k', s=sizes * 0.3, alpha=0.25,
               transform=ccrs.PlateCarree(), zorder=5)

    # Region highlight box
    if show_region_box:
        rect = mpatches.Rectangle(
            (REG_LON[0], REG_LAT[0]),
            REG_LON[1] - REG_LON[0],
            REG_LAT[1] - REG_LAT[0],
            linewidth=2.0, edgecolor='#e67e22',
            facecolor='none', linestyle='--',
            transform=ccrs.PlateCarree(), zorder=6
        )
        ax.add_patch(rect)
        ax.text(REG_LON[0] + 0.15, REG_LAT[1] + 0.25,
                "Hokuriku-Tohoku", fontsize=7.5,
                color='#e67e22', fontweight='bold',
                transform=ccrs.PlateCarree(), zorder=7)

    # Noto star marker
    if show_noto_star:
        ax.plot(137.2, 37.5, marker='*', markersize=14,
                color='#8e44ad', transform=ccrs.PlateCarree(),
                zorder=8, markeredgecolor='white', markeredgewidth=0.8)
        ax.text(137.8, 37.8, "Noto\nMw7.5", fontsize=7.5,
                color='#8e44ad', fontweight='bold',
                transform=ccrs.PlateCarree(), zorder=8)

    n_st = len(plot_df)
    mean_b = plot_df['mean_bias'].mean()
    ax.text(0.01, 0.01, f"n={n_st} stations  |  mean={mean_b:+.3f} log₁₀",
            transform=ax.transAxes, fontsize=7.5, va='bottom',
            color='#2c3e50',
            bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=2))

    ax.set_title(title, fontsize=11, pad=6)
    return cf


# ──────────────────────────────────────────
# Time-series panel drawer (Panel C)
# ──────────────────────────────────────────

def draw_timeseries_panel(ax1, summary_df: pd.DataFrame):
    """Draw the regional monthly bias trend (Panel C)."""
    months = summary_df['month'].tolist()
    x = range(len(months))

    # Secondary axis: record count
    ax2 = ax1.twinx()
    ax2.bar(x, summary_df['record_count'], color='#b0b0b0',
            alpha=0.20, label='Record Count (n)', zorder=1)
    ax2.set_ylabel("Record Count (n)", color='#909090', fontsize=9)
    ax2.tick_params(axis='y', labelcolor='#909090', labelsize=8)
    ax2.yaxis.set_major_formatter(
        ticker.FuncFormatter(lambda v, _: f'{int(v):,}'))

    # Bias trend
    ax1.plot(x, summary_df['mean_bias'], marker='s', color='#e74c3c',
             linewidth=2.0, label='Mean Site Bias', zorder=3, markersize=4)
    ax1.fill_between(x,
                     summary_df['mean_bias'] - summary_df['std_bias'],
                     summary_df['mean_bias'] + summary_df['std_bias'],
                     color='#e74c3c', alpha=0.15, label='±1σ', zorder=2)
    ax1.plot(x, summary_df['median_bias'], linestyle='--',
             color='#c0392b', linewidth=1.2, alpha=0.7,
             label='Median Bias', zorder=3)
    ax1.axhline(0, color='k', linewidth=0.7, linestyle=':', alpha=0.5)

    # Annotate notable events
    for ev_month, label in NOTABLE_EVENTS.items():
        if ev_month in months:
            xi = months.index(ev_month)
            yv = summary_df.loc[summary_df['month'] == ev_month,
                                'mean_bias'].values[0]
            ax1.axvline(xi, color='#8e44ad', linewidth=1.5,
                        linestyle='--', alpha=0.8, zorder=2)
            ax1.annotate(label, xy=(xi, yv),
                         xytext=(xi + 0.6, yv + 0.06),
                         fontsize=8.5, color='#8e44ad',
                         arrowprops=dict(arrowstyle='->', color='#8e44ad',
                                         lw=1.0))

    ax1.set_xticks(list(x))
    ax1.set_xticklabels(months, rotation=45, ha='right', fontsize=7.5)
    ax1.set_ylabel("Site Bias  (Actual − Predicted)  [log₁₀]", fontsize=10)
    ax1.set_xlabel("Month", fontsize=10)
    ax1.set_title(
        f"Regional Monthly Trend: {REG_NAME.replace('_', ' ')}  "
        f"[Lat {REG_LAT[0]}–{REG_LAT[1]}°N, Lon {REG_LON[0]}–{REG_LON[1]}°E]",
        fontsize=10, pad=5
    )

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               loc='upper left', fontsize=8.5, framealpha=0.9)


# ──────────────────────────────────────────
# Main dashboard assembly
# ──────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    files = get_target_files()
    if not files:
        print(f"[10] No CSV files for {START_MONTH}–{END_MONTH}")
        return

    try:
        st_list = load_station_list()
        all_station_df, noto_df, summary_df = load_all_data(files, st_list)

        if summary_df.empty:
            print("[10] No regional data for Panel C. Aborting.")
            return

        # ── Layout: 2 rows, 2 cols ──
        # Row 0: [Map Panel A | Map Panel B]  (maps, equal width)
        # Row 1: [Panel C — full width time-series]
        fig = plt.figure(figsize=(22, 20))
        gs  = fig.add_gridspec(
            2, 2,
            height_ratios=[1.4, 0.9],
            hspace=0.28, wspace=0.08,
            left=0.04, right=0.93, top=0.93, bottom=0.07
        )

        # ── Panel A: full-period average national map ──
        ax_a = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
        cf_a = draw_map_panel(
            ax_a, all_station_df,
            title=f"(A) National Mean Site Bias  [{START_MONTH} – {END_MONTH}]",
            show_region_box=True, show_noto_star=False
        )

        # ── Panel B: Noto EQ month snapshot ──
        ax_b = fig.add_subplot(gs[0, 1], projection=ccrs.PlateCarree())
        if not noto_df.empty:
            cf_b = draw_map_panel(
                ax_b, noto_df,
                title=f"(B) National Bias Snapshot — {NOTO_MONTH}  [2024 Noto EQ Month]",
                show_region_box=True, show_noto_star=True
            )
        else:
            ax_b.text(0.5, 0.5, f"No data for {NOTO_MONTH}",
                      ha='center', va='center', transform=ax_b.transAxes)
            ax_b.set_title(f"(B) {NOTO_MONTH} — No Data", fontsize=11)
            cf_b = cf_a  # use same cf for colorbar

        # ── Shared colorbar for both maps ──
        cbar_ax = fig.add_axes([0.945, 0.54, 0.012, 0.38])
        cbar = fig.colorbar(cf_a, cax=cbar_ax, extend='both')
        cbar.set_label("Mean Site Bias  (Actual − Predicted)  [log₁₀]",
                       fontsize=9, labelpad=8)
        cbar.ax.tick_params(labelsize=8)

        # ── Panel C: regional time-series ──
        ax_c = fig.add_subplot(gs[1, :])  # spans both columns
        draw_timeseries_panel(ax_c, summary_df)

        # ── Master title ──
        fig.suptitle(
            "Integrated National Seismic Site Bias Analysis\n"
            f"Spatial Distribution and Temporal Trend  ({START_MONTH} → {END_MONTH})",
            fontsize=15, fontweight='bold', y=0.97
        )

        # ── Save ──
        out_path = OUTPUT_DIR / "10_integrated_bias_dashboard.pdf"
        fig.savefig(out_path, bbox_inches='tight', dpi=300, facecolor='white')
        plt.close(fig)
        print(f"\n[10] Dashboard saved → {out_path}")

        # ── Summary stats ──
        print("\n[10] Summary statistics:")
        print(f"  Full-period stations : {len(all_station_df)}")
        print(f"  Full-period mean bias: "
              f"{all_station_df['mean_bias'].mean():+.4f} log₁₀")
        if not noto_df.empty:
            print(f"  Noto month mean bias : "
                  f"{noto_df['mean_bias'].mean():+.4f} log₁₀")
            print(f"  Noto anomaly vs mean : "
                  f"{noto_df['mean_bias'].mean() - all_station_df['mean_bias'].mean():+.4f} log₁₀")
        print(f"  Regional months      : {len(summary_df)}")
        print(f"  Regional total records: {summary_df['record_count'].sum():,}")

    finally:
        if SNAPSHOT_CSV.exists():
            SNAPSHOT_CSV.unlink()


if __name__ == "__main__":
    main()
