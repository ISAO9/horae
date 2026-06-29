# Copyright (c) 2026 Isao Kurosawa. Released under the MIT License (see LICENSE).
# SPDX-License-Identifier: MIT

import os
import shutil
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from pathlib import Path

# =============================================================================
# [2026-03-17] src/05_seasonal_bias_trends.py
#
# Purpose:
#   Integrate monthly hazard analysis results from 2023-04 to 2025-10,
#   compute site bias (actual - predicted) per month for a selected region,
#   and produce a publication-quality time-series trend plot saved as PDF.
#
# Fix history:
#   v1: station_list.csv path corrected to data/hazard_analysis/station_list.csv
#   v2: [THIS VERSION] Station name normalization added.
#       Root cause of "no stations in region bbox":
#         - station_list.csv  : name column   = "N.WNNH"  (dot-prefixed format)
#         - monthly CSV       : station column = "WNNH"   (suffix only)
#         - pd.merge (inner) returned 0 rows → bbox filter always saw empty df
#       Fix: normalize st_list['name'] → st_list['station'] via split('.')[-1],
#            identical to the shared station-normalisation pattern.
# =============================================================================

# ==========================================
# Path configuration  (relative to project root)
# ==========================================
PROJECT_ROOT     = Path(__file__).resolve().parent.parent
CSV_DIR          = PROJECT_ROOT / "data" / "hazard_analysis" / "monthly_results"
STATION_LIST_CSV = PROJECT_ROOT / "data" / "hazard_analysis" / "station_list.csv"
SNAPSHOT_CSV     = PROJECT_ROOT / "data" / "hazard_analysis" / "snapshot_52_temp.csv"
OUTPUT_DIR       = PROJECT_ROOT / "PDF"

START_MONTH = "2023-04"
END_MONTH   = "2025-10"

# Region of interest (Hokuriku + southern Tohoku)
LAT_RANGE   = (36.0, 41.0)
LON_RANGE   = (136.0, 142.0)
REGION_NAME = "Hokuriku_Tohoku_Selected"

# Notable earthquake events to annotate {month-str: label}
NOTABLE_EVENTS = {
    "2024-01": "2024 Noto EQ (Mw7.5)",
}
# ==========================================


def get_target_files() -> list:
    """Return sorted monthly CSV files within [START_MONTH, END_MONTH]."""
    return [
        f for f in sorted(CSV_DIR.glob("20*.csv"))
        if START_MONTH <= f.stem <= END_MONTH
    ]


def load_station_list() -> pd.DataFrame:
    """
    Load station metadata with snapshot copy for process safety.
    Key fix (v2): normalize 'name' column to 'station' key by stripping
    the leading 'N.' prefix  (e.g. 'N.WNNH' -> 'WNNH'), so it matches
    the station identifier used in monthly result CSVs.
    Same shared station-normalisation logic.
    """
    if not STATION_LIST_CSV.exists():
        raise FileNotFoundError(
            f"Station list not found: {STATION_LIST_CSV}\n"
            "Expected: data/hazard_analysis/station_list.csv"
        )
    shutil.copy2(STATION_LIST_CSV, SNAPSHOT_CSV)
    df = pd.read_csv(SNAPSHOT_CSV)

    # Normalize: "N.WNNH" -> "WNNH"  (mirrors script 54)
    df['station'] = df['name'].apply(
        lambda x: x.split('.')[-1] if '.' in str(x) else str(x)
    )
    return df


def run_analysis():
    """
    Main routine:
      1. Load + normalize station list.
      2. Iterate monthly CSVs; merge on normalized 'station' key.
      3. Filter to target region bbox, compute bias statistics per month.
      4. Plot time-series trend and save as PDF.
    """
    files = get_target_files()
    if not files:
        print(f"[05] No CSV files found for {START_MONTH}-{END_MONTH} in:\n  {CSV_DIR}")
        return

    try:
        st_list = load_station_list()
        print(f"[05] Station list loaded: {len(st_list)} entries  "
              f"(lat {st_list['latitude'].min():.1f}-{st_list['latitude'].max():.1f}N, "
              f"lon {st_list['longitude'].min():.1f}-{st_list['longitude'].max():.1f}E)")

        monthly_summary = []
        print(f"[05] Analyzing {len(files)} monthly files "
              f"| region: {REGION_NAME} "
              f"[{LAT_RANGE[0]}-{LAT_RANGE[1]}N, {LON_RANGE[0]}-{LON_RANGE[1]}E]")

        for f in files:
            month = f.stem
            df = pd.read_csv(f)

            # Merge on normalized station key
            df = pd.merge(
                df,
                st_list[['station', 'latitude', 'longitude']],
                on='station',
                how='inner'
            )

            if df.empty:
                print(f"  [warn] {month}: merge returned 0 rows  "
                      "- check 'station' column name in monthly CSV.")
                continue

            # Spatial filter
            mask = (
                (df['latitude']  >= LAT_RANGE[0]) & (df['latitude']  <= LAT_RANGE[1]) &
                (df['longitude'] >= LON_RANGE[0]) & (df['longitude'] <= LON_RANGE[1])
            )
            df_region = df[mask].copy()

            if df_region.empty:
                print(f"  [skip] {month}: 0 stations in bbox "
                      f"(merged rows before filter: {len(df)}).")
                continue

            df_region['bias'] = df_region['actual'] - df_region['pred']

            monthly_summary.append({
                'month':        month,
                'mean_bias':    df_region['bias'].mean(),
                'std_bias':     df_region['bias'].std(),
                'median_bias':  df_region['bias'].median(),
                'event_count':  df_region['event_id'].nunique(),
                'record_count': len(df_region),
            })
            print(f"  [ok]   {month}: {len(df_region):,} records, "
                  f"{df_region['event_id'].nunique()} events, "
                  f"mean_bias={df_region['bias'].mean():.4f}")

        if not monthly_summary:
            print("\n[05] No data collected. Diagnostic info:")
            _diagnose_bbox(st_list)
            return

        summary_df = (pd.DataFrame(monthly_summary)
                      .sort_values('month')
                      .reset_index(drop=True))
        print(f"\n[05] Collection complete: {len(summary_df)} months.")
        _plot_and_save(summary_df)

    finally:
        if SNAPSHOT_CSV.exists():
            SNAPSHOT_CSV.unlink()


def _diagnose_bbox(st_list: pd.DataFrame):
    """
    Print diagnostic info when no data is collected, helping the user
    understand whether the bbox or the station key format is the issue.
    """
    in_bbox = st_list[
        (st_list['latitude']  >= LAT_RANGE[0]) & (st_list['latitude']  <= LAT_RANGE[1]) &
        (st_list['longitude'] >= LON_RANGE[0]) & (st_list['longitude'] <= LON_RANGE[1])
    ]
    print(f"  Stations in target bbox: {len(in_bbox)}")
    print(f"  Station list lat range : "
          f"{st_list['latitude'].min():.2f}-{st_list['latitude'].max():.2f}N")
    print(f"  Station list lon range : "
          f"{st_list['longitude'].min():.2f}-{st_list['longitude'].max():.2f}E")
    if len(in_bbox) > 0:
        print(f"  Sample stations in bbox:\n"
              f"{in_bbox[['station','latitude','longitude']].head(5).to_string(index=False)}")
    else:
        print("  -> No stations fall in bbox. Consider widening LAT_RANGE / LON_RANGE.")


def _plot_and_save(summary_df: pd.DataFrame):
    """
    Generate publication-quality time-series figure:
      Primary y-axis  : mean bias +/- 1sigma shading + median bias dashed line
      Secondary y-axis: monthly record count as grey background bars
      Vertical annotation lines for notable earthquake events
    Output: PDF/52_trends_<REGION_NAME>.pdf
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sns.set_context("paper", font_scale=1.25)
    sns.set_style("whitegrid")

    fig, ax1 = plt.subplots(figsize=(16, 7))
    months = summary_df['month'].tolist()
    x = range(len(months))

    # Secondary axis: record count (background bars)
    ax2 = ax1.twinx()
    ax2.bar(x, summary_df['record_count'], color='#b0b0b0', alpha=0.25,
            label='Record Count (n)', zorder=1)
    ax2.set_ylabel("Record Count (n)", color='#707070', fontsize=11)
    ax2.tick_params(axis='y', labelcolor='#707070')
    ax2.yaxis.set_major_formatter(
        ticker.FuncFormatter(lambda v, _: f'{int(v):,}'))

    # Primary axis: bias trend
    ax1.plot(x, summary_df['mean_bias'],
             marker='s', color='#e74c3c', linewidth=2.0,
             label='Mean Site Bias', zorder=3)
    ax1.fill_between(
        x,
        summary_df['mean_bias'] - summary_df['std_bias'],
        summary_df['mean_bias'] + summary_df['std_bias'],
        color='#e74c3c', alpha=0.15, label='+/-1sigma', zorder=2)
    ax1.plot(x, summary_df['median_bias'],
             linestyle='--', color='#c0392b', linewidth=1.2,
             alpha=0.7, label='Median Bias', zorder=3)
    ax1.axhline(0, color='black', linewidth=0.8, linestyle=':', alpha=0.6)

    # Annotate notable events
    for event_month, label in NOTABLE_EVENTS.items():
        if event_month in months:
            xi = months.index(event_month)
            yval = summary_df.loc[
                summary_df['month'] == event_month, 'mean_bias'].values[0]
            ax1.axvline(xi, color='#8e44ad', linewidth=1.2,
                        linestyle='--', alpha=0.7, zorder=2)
            ax1.annotate(
                label,
                xy=(xi, yval),
                xytext=(xi + 0.4, yval + 0.05),
                fontsize=9, color='#8e44ad',
                arrowprops=dict(arrowstyle='->', color='#8e44ad', lw=1.0),
            )

    # Axis labels / title
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(months, rotation=45, ha='right', fontsize=9)
    ax1.set_ylabel("Site Bias  (Actual - Predicted)  [log10]", fontsize=12)
    ax1.set_xlabel("Month", fontsize=12)
    ax1.set_title(
        f"Seismic Site Bias Monthly Trends  ({START_MONTH} to {END_MONTH})\n"
        f"Region: {REGION_NAME}  "
        f"[Lat {LAT_RANGE[0]}-{LAT_RANGE[1]}N, Lon {LON_RANGE[0]}-{LON_RANGE[1]}E]",
        fontsize=13, pad=12
    )

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               loc='upper left', fontsize=10, framealpha=0.9)

    plt.tight_layout()
    save_path = OUTPUT_DIR / f"52_trends_{REGION_NAME}.pdf"
    fig.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f"\n[05] Figure saved -> {save_path}")

    # Summary stats for paper writing
    print("\n[05] Summary statistics (for manuscript):")
    print(f"  Months analyzed   : {len(summary_df)}")
    print(f"  Overall mean bias : {summary_df['mean_bias'].mean():.4f} log10")
    print(f"  Overall std bias  : {summary_df['std_bias'].mean():.4f} log10")
    print(f"  Total records     : {summary_df['record_count'].sum():,}")
    print(f"  Total events      : {summary_df['event_count'].sum():,}")


if __name__ == "__main__":
    run_analysis()
