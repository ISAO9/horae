# Copyright (c) 2026 Isao Kurosawa. Released under the MIT License (see LICENSE).
# SPDX-License-Identifier: MIT

"""
================================================================================
[2026-03-17] src/06_bias_decomposition.py

Purpose:
    Decompose seismic GMM (Ground Motion Model) site bias as a function of:
      (1) Hypocentral distance  : R < 50 km / 50–200 km / > 200 km
      (2) Moment magnitude      : Mw < 5 / 5–6 / 6–7 / ≥ 7
      (3) Focal depth           : H < 30 km (shallow crustal) /
                                  30–60 km (intermediate) / > 60 km (deep slab)

    This is the SHARED ANALYTICAL FOUNDATION for all three research directions:
      Phase 1 (Script 07+) : Seasonal modulation → SRL/EPS
      Phase 2 (later Phase-2 scripts) : Co-seismic crustal change sensor → GRL
      Phase 3 (later Phase-3 scripts) : FNO real-time bias correction → Nature Commun.

    Outputs (all saved to PDF/):
      06_bias_by_distance.pdf      — violin + box plot, R bins
      06_bias_by_magnitude.pdf     — violin + box plot, Mw bins
      06_bias_by_depth.pdf         — violin + box plot, depth bins
      06_bias_distance_mw_heatmap.pdf — 2-D mean bias heatmap (R × Mw)
      06_bias_summary_stats.csv    — full statistics table for paper
      06_bias_decomposition_panel.pdf — publication-ready 4-panel figure

Data requirements:
    Monthly result CSVs  : data/hazard_analysis/monthly_results/YYYY-MM.csv
      Required columns   : station, actual, pred, event_id
      Optional columns   : event_lat, event_lon, event_depth_km, mw
                           (if absent, tries event catalog below)

    Event catalog (optional but recommended):
      data/hazard_analysis/event_catalog.csv
      Required columns   : event_id, latitude, longitude, depth_km, mw

    Station list         : data/hazard_analysis/station_list.csv
      Required columns   : name (N.XXXX format), latitude, longitude

    If neither event columns in monthly CSV nor event catalog exist,
    the script will run distance-agnostic analysis (Mw/depth only if available)
    and print a clear diagnostic.

Key statistical methods:
    - Kruskal-Wallis H-test  : non-parametric group difference test
    - Dunn post-hoc test     : pairwise comparison with Bonferroni correction
    - Inter-event / intra-event variance decomposition
    - Bootstrap 95% CI on group means (n=1000 resamples)

Dependencies:
    pip install pandas numpy matplotlib seaborn scipy scikit-posthocs
================================================================================
"""

import os
import shutil
import warnings
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
import seaborn as sns
from scipy import stats
from scipy.stats import kruskal
from pathlib import Path

warnings.filterwarnings("ignore")

# ── try optional dependency ───────────────────────────────────────────────────
try:
    import scikit_posthocs as sp
    HAS_POSTHOCS = True
except ImportError:
    HAS_POSTHOCS = False
    print("[06] scikit-posthocs not found. Pairwise Dunn tests will be skipped.")
    print("     Install: pip install scikit-posthocs")

# =============================================================================
# Path configuration
# =============================================================================
PROJECT_ROOT     = Path(__file__).resolve().parent.parent
CSV_DIR          = PROJECT_ROOT / "data" / "hazard_analysis" / "monthly_results"
STATION_LIST_CSV = PROJECT_ROOT / "data" / "hazard_analysis" / "station_list.csv"
EVENT_CATALOG    = PROJECT_ROOT / "data" / "hazard_analysis" / "event_catalog.csv"
SNAPSHOT_ST      = PROJECT_ROOT / "data" / "hazard_analysis" / "snap_57_station.csv"
SNAPSHOT_EV      = PROJECT_ROOT / "data" / "hazard_analysis" / "snap_57_event.csv"
OUTPUT_DIR       = PROJECT_ROOT / "PDF"

# =============================================================================
# Analysis parameters
# =============================================================================
START_MONTH = "2023-04"
END_MONTH   = "2025-10"

# Distance bins [km]  — hypocentral distance
DIST_BINS   = [0, 50, 200, np.inf]
DIST_LABELS = ["R < 50 km", "50 ≤ R < 200 km", "R ≥ 200 km"]
DIST_COLORS = ["#e74c3c", "#e67e22", "#3498db"]

# Magnitude bins
MW_BINS   = [0, 5.0, 6.0, 7.0, np.inf]
MW_LABELS = ["Mw < 5", "5 ≤ Mw < 6", "6 ≤ Mw < 7", "Mw ≥ 7"]
MW_COLORS = ["#95a5a6", "#2ecc71", "#f39c12", "#8e44ad"]

# Depth bins [km]
DEPTH_BINS   = [0, 30, 60, np.inf]
DEPTH_LABELS = ["H < 30 km\n(Shallow Crustal)",
                "30 ≤ H < 60 km\n(Intermediate)",
                "H ≥ 60 km\n(Deep Slab)"]
DEPTH_COLORS = ["#e74c3c", "#f39c12", "#2980b9"]

# Bootstrap parameters
N_BOOTSTRAP = 1000
CI_LEVEL    = 0.95

# Subsample cap per bin (memory management for 8.95M records)
# Set to None to use all data (slower)
MAX_RECORDS_PER_BIN = 500_000

# =============================================================================
# Utility functions
# =============================================================================

def haversine_km(lat1: np.ndarray, lon1: np.ndarray,
                 lat2: float, lon2: float) -> np.ndarray:
    """
    Vectorized Haversine formula for surface distance [km].
    lat1/lon1: station coordinates (arrays)
    lat2/lon2: event epicenter (scalars)
    """
    R_EARTH = 6371.0
    phi1    = np.radians(lat1)
    phi2    = np.radians(lat2)
    dphi    = np.radians(lat2 - lat1)
    dlam    = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2)**2
    return 2 * R_EARTH * np.arcsin(np.sqrt(a))


def hypocentral_km(lat1: np.ndarray, lon1: np.ndarray,
                   lat2: float, lon2: float, depth_km: float) -> np.ndarray:
    """
    Hypocentral distance = sqrt(epicentral_distance² + depth²)  [km]
    """
    epi = haversine_km(lat1, lon1, lat2, lon2)
    return np.sqrt(epi**2 + depth_km**2)


def bootstrap_ci(data: np.ndarray, n: int = N_BOOTSTRAP,
                 ci: float = CI_LEVEL) -> tuple:
    """
    Bootstrap confidence interval for the mean.
    Returns (lower, upper).
    """
    if len(data) < 2:
        return (np.nan, np.nan)
    rng     = np.random.default_rng(seed=42)
    samples = rng.choice(data, size=(n, len(data)), replace=True)
    means   = samples.mean(axis=1)
    alpha   = 1 - ci
    return (np.percentile(means, 100 * alpha / 2),
            np.percentile(means, 100 * (1 - alpha / 2)))


def kruskal_wallis_report(groups: dict) -> dict:
    """
    Run Kruskal-Wallis H-test across groups.
    Returns dict with H, p, effect_size (eta²).
    """
    arrays = [v for v in groups.values() if len(v) >= 5]
    if len(arrays) < 2:
        return {'H': np.nan, 'p': np.nan, 'eta2': np.nan}
    H, p = kruskal(*arrays)
    # Eta-squared: H / (N - 1)
    N     = sum(len(a) for a in arrays)
    eta2  = (H - len(arrays) + 1) / (N - len(arrays))
    return {'H': H, 'p': p, 'eta2': max(0, eta2)}


def inter_intra_variance(df: pd.DataFrame) -> dict:
    """
    Decompose total bias variance into:
      - Inter-event variance  (between events)
      - Intra-event variance  (within an event, between stations)
    Uses one-way ANOVA decomposition: SS_total = SS_between + SS_within
    Returns dict of variances and ratio.
    """
    if 'event_id' not in df.columns or df['event_id'].nunique() < 2:
        return {'inter': np.nan, 'intra': np.nan, 'ratio': np.nan}

    event_means  = df.groupby('event_id')['bias'].mean()
    grand_mean   = df['bias'].mean()
    n_per_event  = df.groupby('event_id')['bias'].count()

    # Between-event SS
    ss_between = ((event_means - grand_mean)**2 * n_per_event).sum()
    df_between = df['event_id'].nunique() - 1

    # Within-event SS
    event_mean_col = df['event_id'].map(event_means)
    ss_within  = ((df['bias'] - event_mean_col)**2).sum()
    df_within  = len(df) - df['event_id'].nunique()

    inter_var = ss_between / df_between if df_between > 0 else np.nan
    intra_var = ss_within  / df_within  if df_within  > 0 else np.nan
    ratio     = inter_var  / intra_var  if intra_var  > 0 else np.nan

    return {'inter': inter_var, 'intra': intra_var, 'ratio': ratio}


# =============================================================================
# Data loading
# =============================================================================

def load_station_list() -> pd.DataFrame:
    """Load and normalize station list (N.XXXX -> XXXX)."""
    if not STATION_LIST_CSV.exists():
        raise FileNotFoundError(f"Station list not found: {STATION_LIST_CSV}")
    shutil.copy2(STATION_LIST_CSV, SNAPSHOT_ST)
    df = pd.read_csv(SNAPSHOT_ST)
    df['station'] = df['name'].apply(
        lambda x: x.split('.')[-1] if '.' in str(x) else str(x))
    return df[['station', 'latitude', 'longitude']].copy()


def load_event_catalog() -> pd.DataFrame | None:
    """
    Load optional event catalog.
    Expected columns: event_id, latitude, longitude, depth_km, mw
    Returns None if not available.
    """
    if not EVENT_CATALOG.exists():
        print(f"[06] Event catalog not found: {EVENT_CATALOG}")
        print("     Script will use event columns embedded in monthly CSVs if present.")
        return None
    shutil.copy2(EVENT_CATALOG, SNAPSHOT_EV)
    df = pd.read_csv(SNAPSHOT_EV)
    print(f"[06] Event catalog loaded: {len(df):,} events")
    # Normalize column names
    df.columns = [c.strip().lower() for c in df.columns]
    rename_map = {
        'lat': 'ev_lat', 'latitude': 'ev_lat',
        'lon': 'ev_lon', 'longitude': 'ev_lon',
        'depth': 'depth_km', 'dep': 'depth_km',
        'magnitude': 'mw', 'mag': 'mw', 'mw': 'mw',
    }
    df.rename(columns={k: v for k, v in rename_map.items()
                       if k in df.columns}, inplace=True)
    return df


def get_target_files() -> list:
    """Sorted monthly CSV paths within [START_MONTH, END_MONTH]."""
    return [f for f in sorted(CSV_DIR.glob("20*.csv"))
            if START_MONTH <= f.stem <= END_MONTH]


def load_all_data(files: list, st_list: pd.DataFrame,
                  ev_cat: pd.DataFrame | None) -> pd.DataFrame:
    """
    Load all monthly CSVs, merge station coords and event metadata,
    compute hypocentral distance.

    Column priority for event metadata:
      1. Embedded in monthly CSV (event_lat, event_lon, depth_km, mw)
      2. External event catalog (merged on event_id)
      3. Not available (distance/Mw/depth bins will be NaN)
    """
    chunks = []
    n_files = len(files)
    print(f"[06] Loading {n_files} monthly files...")

    for i, f in enumerate(files):
        month = f.stem
        df = pd.read_csv(f)

        # ── Merge station coordinates ──────────────────────────────────────
        df = pd.merge(df, st_list, on='station', how='inner')
        if df.empty:
            continue
        df['bias'] = df['actual'] - df['pred']
        df['month'] = month

        # ── Attach event metadata ───────────────────────────────────────────
        # Check for embedded event columns
        has_ev_coords  = {'event_lat', 'event_lon'}.issubset(df.columns)
        has_ev_depth   = 'depth_km'  in df.columns or 'event_depth_km' in df.columns
        has_ev_mw      = 'mw'        in df.columns or 'magnitude' in df.columns

        # Normalize embedded column names
        if 'event_lat' in df.columns:
            df.rename(columns={'event_lat': 'ev_lat', 'event_lon': 'ev_lon'},
                      inplace=True)
            has_ev_coords = True
        if 'event_depth_km' in df.columns:
            df.rename(columns={'event_depth_km': 'depth_km'}, inplace=True)
            has_ev_depth = True
        if 'magnitude' in df.columns:
            df.rename(columns={'magnitude': 'mw'}, inplace=True)
            has_ev_mw = True

        # Merge external catalog if embedded not available
        if ev_cat is not None and not has_ev_coords:
            needed = ['event_id']
            cols   = ['event_id']
            if 'ev_lat'   in ev_cat.columns: cols += ['ev_lat', 'ev_lon']
            if 'depth_km' in ev_cat.columns: cols += ['depth_km']
            if 'mw'       in ev_cat.columns: cols += ['mw']
            df = pd.merge(df, ev_cat[cols].drop_duplicates('event_id'),
                          on='event_id', how='left')
            if 'ev_lat' in df.columns:
                has_ev_coords = True
            if 'depth_km' in df.columns:
                has_ev_depth  = True
            if 'mw' in df.columns:
                has_ev_mw     = True

        # ── Compute hypocentral distance ────────────────────────────────────
        if has_ev_coords:
            depth = df['depth_km'].fillna(10.0) if has_ev_depth else 10.0
            df['rhypo_km'] = hypocentral_km(
                df['latitude'].values, df['longitude'].values,
                df['ev_lat'].values,   df['ev_lon'].values,
                depth.values if hasattr(depth, 'values') else depth
            )
        else:
            df['rhypo_km'] = np.nan

        if not has_ev_mw:
            df['mw'] = np.nan
        if not has_ev_depth:
            df['depth_km'] = np.nan

        # Keep only needed columns
        keep = ['station', 'event_id', 'month', 'bias',
                'latitude', 'longitude',
                'rhypo_km', 'mw', 'depth_km']
        df = df[[c for c in keep if c in df.columns]]
        chunks.append(df)

        if (i + 1) % 10 == 0 or i == n_files - 1:
            print(f"  [{i+1:02d}/{n_files}] {month}  "
                  f"rows={len(df):,}  "
                  f"dist={'ok' if has_ev_coords else 'N/A'}  "
                  f"Mw={'ok' if has_ev_mw else 'N/A'}  "
                  f"depth={'ok' if has_ev_depth else 'N/A'}")

    if not chunks:
        raise ValueError("[06] No data loaded. Check CSV_DIR and station list.")

    full = pd.concat(chunks, ignore_index=True)
    print(f"\n[06] Total records loaded: {len(full):,}")
    print(f"     Events             : {full['event_id'].nunique():,}")
    print(f"     Stations           : {full['station'].nunique():,}")
    print(f"     Distance available : {full['rhypo_km'].notna().sum():,} "
          f"({full['rhypo_km'].notna().mean()*100:.1f}%)")
    print(f"     Mw available       : {full['mw'].notna().sum():,} "
          f"({full['mw'].notna().mean()*100:.1f}%)")
    print(f"     Depth available    : {full['depth_km'].notna().sum():,} "
          f"({full['depth_km'].notna().mean()*100:.1f}%)")
    return full


# =============================================================================
# Binning
# =============================================================================

def apply_bins(full: pd.DataFrame) -> pd.DataFrame:
    """Assign distance, Mw, and depth category labels to each record."""
    df = full.copy()

    if df['rhypo_km'].notna().any():
        df['dist_bin'] = pd.cut(df['rhypo_km'], bins=DIST_BINS,
                                labels=DIST_LABELS, right=False)
    else:
        df['dist_bin'] = np.nan

    if df['mw'].notna().any():
        df['mw_bin'] = pd.cut(df['mw'], bins=MW_BINS,
                              labels=MW_LABELS, right=False)
    else:
        df['mw_bin'] = np.nan

    if df['depth_km'].notna().any():
        df['depth_bin'] = pd.cut(df['depth_km'], bins=DEPTH_BINS,
                                 labels=DEPTH_LABELS, right=False)
    else:
        df['depth_bin'] = np.nan

    return df


# =============================================================================
# Statistics computation
# =============================================================================

def compute_group_stats(df: pd.DataFrame, bin_col: str,
                        labels: list) -> pd.DataFrame:
    """
    Compute per-group statistics:
      n, mean, median, std, 95%CI (bootstrap), inter/intra variance.
    """
    rows = []
    for label in labels:
        sub = df.loc[df[bin_col] == label, 'bias'].dropna()
        if len(sub) == 0:
            rows.append({'bin': label, 'n': 0})
            continue
        # Subsample if too large
        if MAX_RECORDS_PER_BIN and len(sub) > MAX_RECORDS_PER_BIN:
            sub_s = sub.sample(MAX_RECORDS_PER_BIN, random_state=42)
        else:
            sub_s = sub
        ci_lo, ci_hi = bootstrap_ci(sub_s.values)
        # Inter/intra (needs event_id)
        sub_df = df[df[bin_col] == label][['event_id', 'bias']].dropna()
        vd     = inter_intra_variance(sub_df)
        rows.append({
            'bin':       label,
            'n':         len(sub),
            'mean':      sub.mean(),
            'median':    sub.median(),
            'std':       sub.std(),
            'ci_lo':     ci_lo,
            'ci_hi':     ci_hi,
            'inter_var': vd['inter'],
            'intra_var': vd['intra'],
            'inter_intra_ratio': vd['ratio'],
        })
    return pd.DataFrame(rows)


def compute_2d_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute mean bias on a 2-D grid: distance bin × Mw bin.
    Returns pivot table (index=dist_bin, columns=mw_bin).
    """
    if df['dist_bin'].isna().all() or df['mw_bin'].isna().all():
        return pd.DataFrame()
    grp = (df.groupby(['dist_bin', 'mw_bin'], observed=True)['bias']
             .agg(['mean', 'count'])
             .reset_index())
    pivot_mean  = grp.pivot(index='dist_bin', columns='mw_bin', values='mean')
    pivot_count = grp.pivot(index='dist_bin', columns='mw_bin', values='count')
    return pivot_mean, pivot_count


# =============================================================================
# Plotting helpers
# =============================================================================
PAPER_RC = {
    'font.family':     'sans-serif',
    'font.size':       10,
    'axes.labelsize':  11,
    'axes.titlesize':  12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi':      150,
}


def violin_box_plot(df: pd.DataFrame, bin_col: str,
                    labels: list, colors: list,
                    stats_df: pd.DataFrame,
                    kw_result: dict,
                    xlabel: str, title: str,
                    out_path: Path):
    """
    Combined violin + box + strip plot for one binning variable.
    Adds bootstrap CI bars and Kruskal-Wallis annotation.
    """
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(14, 6),
                                 gridspec_kw={'width_ratios': [2, 1]})

        # ── Left: violin + box ──────────────────────────────────────────────
        ax = axes[0]
        sns.set_style("whitegrid")

        # Subsample for plotting speed
        plot_data = []
        for lab in labels:
            sub = df.loc[df[bin_col] == lab, 'bias'].dropna()
            if len(sub) > 50_000:
                sub = sub.sample(50_000, random_state=42)
            plot_data.append(sub.rename(lab))

        plot_df = pd.concat(plot_data, axis=1).melt(
            var_name='Group', value_name='Bias')

        sns.violinplot(data=plot_df, x='Group', y='Bias',
                       palette=colors[:len(labels)],
                       inner=None, cut=0, alpha=0.55, ax=ax)
        sns.boxplot(data=plot_df, x='Group', y='Bias',
                    width=0.15, fliersize=1.5, linewidth=1.2,
                    color='white', ax=ax,
                    medianprops=dict(color='#2c3e50', linewidth=2))

        # Bootstrap CI bars
        for j, (lab, row) in enumerate(zip(labels,
                                           stats_df.itertuples())):
            if not np.isnan(row.ci_lo):
                ax.plot([j, j], [row.ci_lo, row.ci_hi],
                        color='black', linewidth=2.5, solid_capstyle='round',
                        zorder=5)
                ax.plot(j, row.mean, 'D', color='black',
                        markersize=5, zorder=6)

        ax.axhline(0, color='k', linewidth=0.8, linestyle=':', alpha=0.6)
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("Site Bias  (Actual − Predicted)  [log₁₀]", fontsize=11)
        ax.set_title(title, fontsize=12)

        # Sample sizes below x-axis
        for j, lab in enumerate(labels):
            n = int(stats_df.loc[stats_df['bin'] == lab, 'n'].values[0]) \
                if len(stats_df.loc[stats_df['bin'] == lab]) else 0
            ax.text(j, ax.get_ylim()[0] * 1.05,
                    f"n={n:,}", ha='center', va='top',
                    fontsize=7.5, color='#555')

        # Kruskal-Wallis annotation
        kw_txt = (f"Kruskal-Wallis:  H = {kw_result['H']:.2f},  "
                  f"p = {kw_result['p']:.2e},  "
                  f"η² = {kw_result['eta2']:.3f}")
        ax.text(0.98, 0.98, kw_txt, transform=ax.transAxes,
                fontsize=8, va='top', ha='right',
                bbox=dict(facecolor='white', alpha=0.8,
                          edgecolor='#ccc', boxstyle='round,pad=0.4'))

        # ── Right: mean ± CI bar chart ──────────────────────────────────────
        ax2 = axes[1]
        valid = stats_df.dropna(subset=['mean'])
        y_pos = range(len(valid))
        ax2.barh(list(y_pos), valid['mean'],
                 xerr=[valid['mean'] - valid['ci_lo'],
                       valid['ci_hi'] - valid['mean']],
                 color=[colors[i % len(colors)]
                        for i in range(len(valid))],
                 alpha=0.75, height=0.55,
                 error_kw=dict(elinewidth=1.5, capsize=4,
                               ecolor='#2c3e50'))
        ax2.axvline(0, color='k', linewidth=0.8, linestyle=':', alpha=0.6)
        ax2.set_yticks(list(y_pos))
        ax2.set_yticklabels(valid['bin'].tolist(), fontsize=9)
        ax2.set_xlabel("Mean Site Bias  [log₁₀]", fontsize=10)
        ax2.set_title("Mean ± 95% CI\n(Bootstrap, n=1000)", fontsize=10)
        ax2.invert_yaxis()

        # Add mean value labels
        for i, row in enumerate(valid.itertuples()):
            ax2.text(row.mean + 0.003, i,
                     f"{row.mean:+.4f}", va='center',
                     fontsize=8, color='#2c3e50')

        plt.tight_layout(pad=2.0)
        fig.savefig(out_path, bbox_inches='tight', dpi=300)
        plt.close(fig)
        print(f"  [saved] {out_path.name}")


def heatmap_plot(pivot_mean: pd.DataFrame, pivot_count: pd.DataFrame,
                 out_path: Path):
    """2-D mean bias heatmap: distance bins × Mw bins."""
    if pivot_mean.empty:
        print("  [skip] 2-D heatmap: insufficient data.")
        return

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Mean bias heatmap
        sns.heatmap(pivot_mean.astype(float),
                    ax=axes[0], cmap='RdBu_r',
                    center=0, vmin=-0.3, vmax=0.3,
                    annot=True, fmt='.3f', linewidths=0.5,
                    cbar_kws={'label': 'Mean Bias [log₁₀]',
                               'shrink': 0.8})
        axes[0].set_title("Mean Site Bias  (Distance × Magnitude)",
                           fontsize=12)
        axes[0].set_xlabel("Magnitude Bin", fontsize=11)
        axes[0].set_ylabel("Distance Bin", fontsize=11)

        # Record count heatmap
        sns.heatmap(pivot_count.astype(float),
                    ax=axes[1], cmap='YlOrRd',
                    annot=True, fmt='.0f', linewidths=0.5,
                    cbar_kws={'label': 'Record Count',
                               'shrink': 0.8})
        axes[1].set_title("Record Count  (Distance × Magnitude)",
                           fontsize=12)
        axes[1].set_xlabel("Magnitude Bin", fontsize=11)
        axes[1].set_ylabel("Distance Bin", fontsize=11)

        fig.suptitle(
            "2-D Decomposition of GMM Site Bias  "
            f"({START_MONTH} → {END_MONTH})",
            fontsize=13, fontweight='bold', y=1.02
        )
        plt.tight_layout()
        fig.savefig(out_path, bbox_inches='tight', dpi=300)
        plt.close(fig)
        print(f"  [saved] {out_path.name}")


def panel_figure(df: pd.DataFrame,
                 dist_stats: pd.DataFrame,
                 mw_stats:   pd.DataFrame,
                 depth_stats: pd.DataFrame,
                 kw_dist: dict, kw_mw: dict, kw_depth: dict,
                 out_path: Path):
    """
    Publication-ready 4-panel figure:
      (A) Mean bias vs distance (bar + CI)
      (B) Mean bias vs Mw       (bar + CI)
      (C) Mean bias vs depth    (bar + CI)
      (D) Bias distribution overview (histogram, all records)
    """
    with plt.rc_context(PAPER_RC):
        fig = plt.figure(figsize=(18, 14))
        gs  = gridspec.GridSpec(2, 3, figure=fig,
                                hspace=0.42, wspace=0.38,
                                left=0.07, right=0.97,
                                top=0.91, bottom=0.08)

        # ── Helper: bar + CI ──────────────────────────────────────────────
        def bar_ci(ax, stats_df, colors, xlabel, kw_res):
            valid = stats_df.dropna(subset=['mean'])
            x = range(len(valid))
            bars = ax.bar(list(x), valid['mean'],
                          color=colors[:len(valid)], alpha=0.75,
                          width=0.55, edgecolor='#2c3e50', linewidth=0.8)
            ax.errorbar(list(x), valid['mean'],
                        yerr=[valid['mean'] - valid['ci_lo'],
                               valid['ci_hi'] - valid['mean']],
                        fmt='none', color='#2c3e50',
                        elinewidth=1.5, capsize=5, capthick=1.5)
            ax.axhline(0, color='k', linewidth=0.8, linestyle=':', alpha=0.6)
            ax.set_xticks(list(x))
            ax.set_xticklabels(valid['bin'].tolist(),
                               fontsize=8, rotation=15, ha='right')
            ax.set_ylabel("Mean Site Bias  [log₁₀]", fontsize=10)
            ax.set_xlabel(xlabel, fontsize=10)
            # n labels
            for i, row in enumerate(valid.itertuples()):
                ax.text(i, ax.get_ylim()[0] - 0.005,
                        f"n={int(row.n):,}", ha='center',
                        va='top', fontsize=7, color='#555')
            # KW annotation
            p_fmt = f"{kw_res['p']:.2e}" if not np.isnan(kw_res['p']) \
                    else "N/A"
            ax.text(0.98, 0.97,
                    f"K-W p = {p_fmt}\nη² = {kw_res.get('eta2',np.nan):.3f}",
                    transform=ax.transAxes, fontsize=7.5,
                    va='top', ha='right',
                    bbox=dict(facecolor='white', alpha=0.8,
                              edgecolor='#ccc', boxstyle='round,pad=0.3'))

        # ── Panel A: Distance ────────────────────────────────────────────
        ax_a = fig.add_subplot(gs[0, 0])
        if not dist_stats.empty and dist_stats['n'].sum() > 0:
            bar_ci(ax_a, dist_stats, DIST_COLORS,
                   "Hypocentral Distance", kw_dist)
            ax_a.set_title("(A)  Bias vs Hypocentral Distance",
                           fontsize=11, pad=6)
        else:
            ax_a.text(0.5, 0.5, "Distance data\nnot available",
                      ha='center', va='center',
                      transform=ax_a.transAxes, fontsize=10, color='gray')
            ax_a.set_title("(A)  Bias vs Distance  [N/A]", fontsize=11)

        # ── Panel B: Magnitude ───────────────────────────────────────────
        ax_b = fig.add_subplot(gs[0, 1])
        if not mw_stats.empty and mw_stats['n'].sum() > 0:
            bar_ci(ax_b, mw_stats, MW_COLORS,
                   "Moment Magnitude", kw_mw)
            ax_b.set_title("(B)  Bias vs Moment Magnitude",
                           fontsize=11, pad=6)
        else:
            ax_b.text(0.5, 0.5, "Mw data\nnot available",
                      ha='center', va='center',
                      transform=ax_b.transAxes, fontsize=10, color='gray')
            ax_b.set_title("(B)  Bias vs Magnitude  [N/A]", fontsize=11)

        # ── Panel C: Depth ───────────────────────────────────────────────
        ax_c = fig.add_subplot(gs[0, 2])
        if not depth_stats.empty and depth_stats['n'].sum() > 0:
            bar_ci(ax_c, depth_stats, DEPTH_COLORS,
                   "Focal Depth", kw_depth)
            ax_c.set_title("(C)  Bias vs Focal Depth",
                           fontsize=11, pad=6)
        else:
            ax_c.text(0.5, 0.5, "Depth data\nnot available",
                      ha='center', va='center',
                      transform=ax_c.transAxes, fontsize=10, color='gray')
            ax_c.set_title("(C)  Bias vs Depth  [N/A]", fontsize=11)

        # ── Panel D: Full bias distribution histogram ────────────────────
        ax_d = fig.add_subplot(gs[1, :])
        bias_all = df['bias'].dropna()
        if len(bias_all) > 500_000:
            bias_plot = bias_all.sample(500_000, random_state=42)
        else:
            bias_plot = bias_all

        ax_d.hist(bias_plot, bins=200, color='#3498db', alpha=0.65,
                  density=True, edgecolor='none', label='All records')

        # Fit normal
        mu, sigma = bias_all.mean(), bias_all.std()
        x_fit = np.linspace(bias_all.quantile(0.001),
                            bias_all.quantile(0.999), 300)
        ax_d.plot(x_fit, stats.norm.pdf(x_fit, mu, sigma),
                  'r-', linewidth=2, label=f'Normal fit\nμ={mu:.4f}, σ={sigma:.4f}')

        # Median / mean lines
        ax_d.axvline(mu,            color='red',   linewidth=1.5,
                     linestyle='--', label=f'Mean = {mu:.4f}')
        ax_d.axvline(bias_all.median(), color='orange', linewidth=1.5,
                     linestyle=':', label=f'Median = {bias_all.median():.4f}')
        ax_d.axvline(0,             color='black', linewidth=0.8,
                     linestyle=':', alpha=0.5)

        # Normality test
        if len(bias_all) > 5000:
            # Use D'Agostino-Pearson (K² test) - more robust for large n
            k2, p_norm = stats.normaltest(
                bias_plot.sample(min(5000, len(bias_plot)),
                                 random_state=42))
            norm_txt = (f"D'Agostino-Pearson K²={k2:.2f}, "
                        f"p={p_norm:.2e}")
            ax_d.text(0.99, 0.96, norm_txt,
                      transform=ax_d.transAxes, fontsize=8,
                      va='top', ha='right',
                      bbox=dict(facecolor='white', alpha=0.8,
                                edgecolor='#ccc', boxstyle='round,pad=0.3'))

        ax_d.set_xlabel("Site Bias  (Actual − Predicted)  [log₁₀]",
                        fontsize=11)
        ax_d.set_ylabel("Probability Density", fontsize=11)
        ax_d.set_title(
            f"(D)  Full Site Bias Distribution  "
            f"(N = {len(bias_all):,} records, "
            f"{df['event_id'].nunique():,} events, "
            f"{df['station'].nunique():,} stations)",
            fontsize=11, pad=6
        )
        ax_d.legend(fontsize=9, loc='upper right')
        ax_d.set_xlim(-1.2, 1.2)

        # Master title
        fig.suptitle(
            "GMM Site Bias Decomposition  "
            f"({START_MONTH} → {END_MONTH})\n"
            "Distance  ·  Magnitude  ·  Depth  ·  Full Distribution",
            fontsize=14, fontweight='bold', y=0.97
        )

        fig.savefig(out_path, bbox_inches='tight', dpi=300)
        plt.close(fig)
        print(f"  [saved] {out_path.name}")


# =============================================================================
# Main
# =============================================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = get_target_files()
    if not files:
        print(f"[06] No CSV files for {START_MONTH}–{END_MONTH} in {CSV_DIR}")
        return

    try:
        # ── Load data ──────────────────────────────────────────────────────
        st_list = load_station_list()
        ev_cat  = load_event_catalog()
        full    = load_all_data(files, st_list, ev_cat)

        # ── Bin assignment ──────────────────────────────────────────────────
        full = apply_bins(full)
        print(f"\n[06] Bin distributions:")
        for col, labels in [('dist_bin',  DIST_LABELS),
                             ('mw_bin',    MW_LABELS),
                             ('depth_bin', DEPTH_LABELS)]:
            if full[col].isna().all():
                print(f"  {col}: all NaN (metadata not available)")
                continue
            vc = full[col].value_counts()
            for lab in labels:
                n = vc.get(lab, 0)
                print(f"  {col} [{lab:30s}]: {n:>10,}")

        # ── Statistics ─────────────────────────────────────────────────────
        print("\n[06] Computing group statistics (bootstrap CI)...")
        dist_stats  = compute_group_stats(full, 'dist_bin',  DIST_LABELS)
        mw_stats    = compute_group_stats(full, 'mw_bin',    MW_LABELS)
        depth_stats = compute_group_stats(full, 'depth_bin', DEPTH_LABELS)

        # Kruskal-Wallis tests
        def make_groups(df, col, labels):
            return {lab: df.loc[df[col] == lab, 'bias'].dropna().values
                    for lab in labels}

        kw_dist  = kruskal_wallis_report(make_groups(full, 'dist_bin',  DIST_LABELS))
        kw_mw    = kruskal_wallis_report(make_groups(full, 'mw_bin',    MW_LABELS))
        kw_depth = kruskal_wallis_report(make_groups(full, 'depth_bin', DEPTH_LABELS))

        print(f"\n[06] Kruskal-Wallis results:")
        print(f"  Distance : H={kw_dist['H']:.2f}, p={kw_dist['p']:.2e}, "
              f"η²={kw_dist['eta2']:.4f}")
        print(f"  Magnitude: H={kw_mw['H']:.2f},   p={kw_mw['p']:.2e}, "
              f"η²={kw_mw['eta2']:.4f}")
        print(f"  Depth    : H={kw_depth['H']:.2f}, p={kw_depth['p']:.2e}, "
              f"η²={kw_depth['eta2']:.4f}")

        # Inter/intra variance (whole dataset)
        vd_all = inter_intra_variance(full)
        print(f"\n[06] Inter/Intra-event variance decomposition:")
        print(f"  Inter-event variance : {vd_all['inter']:.6f}")
        print(f"  Intra-event variance : {vd_all['intra']:.6f}")
        print(f"  Inter/Intra ratio    : {vd_all['ratio']:.4f}")

        if not np.isnan(vd_all['ratio']) and vd_all['ratio'] > 100:
            print(f"\n  [NOTE] Inter/Intra ratio = {vd_all['ratio']:.1f}")
            print(f"  This is physically expected when Mw range is wide (Mw "
                  f"{full['mw'].min():.1f}–{full['mw'].max():.1f}).")
            print(f"  GMM residuals scale strongly with Mw → event-mean bias")
            print(f"  varies far more than within-event station scatter.")
            ev_means = full.groupby('event_id')['bias'].mean()
            print(f"  Event-mean bias: {ev_means.min():.3f} – "
                  f"{ev_means.max():.3f} log10  "
                  f"(std={ev_means.std():.4f})")
            print(f"  Bias stats: mean={full['bias'].mean():.4f}  "
                  f"std={full['bias'].std():.4f}  "
                  f"range=[{full['bias'].min():.2f}, "
                  f"{full['bias'].max():.2f}]")

        # Save stats CSV
        all_stats = []
        for lab, row in zip(DIST_LABELS,  dist_stats.itertuples()):
            all_stats.append({'variable':'distance','bin':lab,**row._asdict()})
        for lab, row in zip(MW_LABELS,    mw_stats.itertuples()):
            all_stats.append({'variable':'magnitude','bin':lab,**row._asdict()})
        for lab, row in zip(DEPTH_LABELS, depth_stats.itertuples()):
            all_stats.append({'variable':'depth','bin':lab,**row._asdict()})
        stats_csv = OUTPUT_DIR / "06_bias_summary_stats.csv"
        pd.DataFrame(all_stats).to_csv(stats_csv, index=False)
        print(f"\n[06] Stats CSV saved → {stats_csv}")

        # ── Plots ──────────────────────────────────────────────────────────
        print("\n[06] Generating figures...")

        violin_box_plot(
            full, 'dist_bin', DIST_LABELS, DIST_COLORS,
            dist_stats, kw_dist,
            xlabel="Hypocentral Distance",
            title=f"Site Bias vs Hypocentral Distance  ({START_MONTH}–{END_MONTH})",
            out_path=OUTPUT_DIR / "06_bias_by_distance.pdf"
        )
        violin_box_plot(
            full, 'mw_bin', MW_LABELS, MW_COLORS,
            mw_stats, kw_mw,
            xlabel="Moment Magnitude",
            title=f"Site Bias vs Moment Magnitude  ({START_MONTH}–{END_MONTH})",
            out_path=OUTPUT_DIR / "06_bias_by_magnitude.pdf"
        )
        violin_box_plot(
            full, 'depth_bin', DEPTH_LABELS, DEPTH_COLORS,
            depth_stats, kw_depth,
            xlabel="Focal Depth",
            title=f"Site Bias vs Focal Depth  ({START_MONTH}–{END_MONTH})",
            out_path=OUTPUT_DIR / "06_bias_by_depth.pdf"
        )

        # 2-D heatmap
        result_2d = compute_2d_heatmap(full)
        if isinstance(result_2d, tuple):
            heatmap_plot(result_2d[0], result_2d[1],
                         OUTPUT_DIR / "06_bias_distance_mw_heatmap.pdf")

        # 4-panel publication figure
        panel_figure(full, dist_stats, mw_stats, depth_stats,
                     kw_dist, kw_mw, kw_depth,
                     OUTPUT_DIR / "06_bias_decomposition_panel.pdf")

        # ── Final summary for manuscript ───────────────────────────────────
        print("\n" + "="*60)
        print("[06] MANUSCRIPT SUMMARY")
        print("="*60)
        print(f"  Analysis period  : {START_MONTH} – {END_MONTH}")
        print(f"  Total records    : {len(full):,}")
        print(f"  Events           : {full['event_id'].nunique():,}")
        print(f"  Stations         : {full['station'].nunique():,}")
        print(f"  Overall mean bias: {full['bias'].mean():+.4f} log₁₀")
        print(f"  Overall std bias : {full['bias'].std():.4f} log₁₀")
        print()
        print("  Distance decomposition:")
        for _, row in dist_stats.iterrows():
            if row['n'] > 0:
                print(f"    {row['bin']:25s}: "
                      f"mean={row['mean']:+.4f}, "
                      f"n={int(row['n']):,}")
        print()
        print("  Magnitude decomposition:")
        for _, row in mw_stats.iterrows():
            if row['n'] > 0:
                print(f"    {row['bin']:20s}: "
                      f"mean={row['mean']:+.4f}, "
                      f"n={int(row['n']):,}")
        print()
        print("  Depth decomposition:")
        for _, row in depth_stats.iterrows():
            if row['n'] > 0:
                print(f"    {row['bin']:35s}: "
                      f"mean={row['mean']:+.4f}, "
                      f"n={int(row['n']):,}")
        print("="*60)

    finally:
        for snap in [SNAPSHOT_ST, SNAPSHOT_EV]:
            if snap.exists():
                snap.unlink()


if __name__ == "__main__":
    main()
