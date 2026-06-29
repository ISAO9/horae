# Copyright (c) 2026 Isao Kurosawa. Released under the MIT License (see LICENSE).
# SPDX-License-Identifier: MIT

"""
================================================================================
[2026-03-17] src/07_seasonal_periodicity.py

Purpose:
    Detect and quantify seasonal modulation of GMM site bias.
    Core analysis for Phase 1 paper (SRL / EPS target):

    "Seasonal Modulation of Seismic Site Amplification Detected from
     29 Million Ground Motion Records across Japan"

Analysis pipeline:
    1. Build monthly mean-bias time-series (national + 4 regions)
    2. FFT power spectrum  → detect dominant periodicities
    3. Permutation test    → assess FFT peak significance (n=1000 shuffles)
    4. One-way ANOVA by season (DJF/MAM/JJA/SON) + Tukey HSD post-hoc
    5. Harmonic regression → fit annual + semi-annual cycles:
         y(t) = μ + A1*cos(2πt/12 + φ1) + A2*cos(2πt/6 + φ2) + ε
    6. Per-station seasonal amplitude mapping (cartopy)
    7. Publication 5-panel figure

Outputs (PDF/):
    07_fft_spectrum.pdf              — power spectral density + permutation CI
    07_seasonal_anova.pdf            — boxplot by season + ANOVA / Tukey table
    07_harmonic_fit.pdf              — time-series + harmonic model overlay
    07_seasonal_spatial_map.pdf      — annual amplitude A1 per station (map)
    07_seasonal_panel.pdf            — 5-panel publication figure
    harmonic_coefficients.csv     — A1, A2, phi1, phi2 per station + region
    07_seasonal_stats.csv            — all test statistics for paper Table 1

Script relations:
    - Uses monthly bias time-series built from same CSVs as scripts 52–57
    - Station normalization identical to scripts 52/54/55/56/57
    - Event catalog (from 57c) used for Mw/depth stratification

Dependencies:
    pip install pandas numpy matplotlib scipy seaborn cartopy statsmodels
================================================================================
"""

import shutil
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
import seaborn as sns
from scipy import stats
from scipy.fft import rfft, rfftfreq
from scipy.optimize import curve_fit
from pathlib import Path

warnings.filterwarnings("ignore")

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False
    print("[07] cartopy not found. Spatial map will use scatter plot fallback.")

try:
    from statsmodels.stats.multicomp import pairwise_tukeyhsd
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False
    print("[07] statsmodels not found. Tukey HSD will be skipped.")

# =============================================================================
# Path configuration
# =============================================================================
PROJECT_ROOT     = Path(__file__).resolve().parent.parent
CSV_DIR          = PROJECT_ROOT / "data" / "hazard_analysis" / "monthly_results"
STATION_LIST_CSV = PROJECT_ROOT / "data" / "hazard_analysis" / "station_list.csv"
EVENT_CATALOG    = PROJECT_ROOT / "data" / "hazard_analysis" / "event_catalog.csv"
SNAP_ST          = PROJECT_ROOT / "data" / "hazard_analysis" / "snap_58_st.csv"
SNAP_EV          = PROJECT_ROOT / "data" / "hazard_analysis" / "snap_58_ev.csv"
OUTPUT_DIR       = PROJECT_ROOT / "PDF"

# =============================================================================
# Analysis parameters
# =============================================================================
START_MONTH = "2023-04"
END_MONTH   = "2025-10"

# Seasons: meteorological definition
SEASON_MAP = {
    12: "DJF", 1: "DJF", 2: "DJF",   # Winter
     3: "MAM", 4: "MAM", 5: "MAM",   # Spring
     6: "JJA", 7: "JJA", 8: "JJA",   # Summer
     9: "SON", 10: "SON", 11: "SON",  # Autumn
}
SEASON_ORDER  = ["DJF", "MAM", "JJA", "SON"]
SEASON_LABELS = ["Winter\n(DJF)", "Spring\n(MAM)",
                 "Summer\n(JJA)", "Autumn\n(SON)"]
SEASON_COLORS = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12"]

# Regional bounding boxes {name: (lat_min, lat_max, lon_min, lon_max)}
REGIONS = {
    "Hokkaido":        (42.0, 46.0, 140.0, 146.0),
    "Tohoku":          (37.0, 42.0, 139.0, 142.0),
    "Kanto":           (35.0, 37.0, 138.5, 141.5),
    "Hokuriku-Chubu":  (35.0, 38.0, 136.0, 139.0),
    "Kinki-Chugoku":   (33.0, 36.0, 130.0, 136.0),
    "Kyushu":          (31.0, 34.0, 129.0, 132.0),
}
REGION_COLORS = ["#8e44ad", "#2980b9", "#27ae60",
                 "#e67e22", "#c0392b", "#16a085"]

# Harmonic model periods [months]
HARMONIC_PERIODS = [12.0, 6.0]   # annual + semi-annual

# FFT permutation test
N_PERMUTATIONS = 1000
SIGNIFICANCE    = 0.05

# Japan bounding box for spatial map
LON_MIN, LON_MAX = 128.0, 146.0
LAT_MIN, LAT_MAX = 30.0,  46.0

# =============================================================================
# Data loading helpers
# =============================================================================

def load_station_list() -> pd.DataFrame:
    shutil.copy2(STATION_LIST_CSV, SNAP_ST)
    df = pd.read_csv(SNAP_ST)
    df['station'] = df['name'].apply(
        lambda x: x.split('.')[-1] if '.' in str(x) else str(x))
    return df[['station', 'latitude', 'longitude']].copy()


def load_event_catalog() -> pd.DataFrame:
    if not EVENT_CATALOG.exists():
        print("[07] No event catalog found. Run 57c first.")
        return pd.DataFrame()
    shutil.copy2(EVENT_CATALOG, SNAP_EV)
    df = pd.read_csv(SNAP_EV)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def get_files() -> list:
    return [f for f in sorted(CSV_DIR.glob("20*.csv"))
            if START_MONTH <= f.stem <= END_MONTH]


# =============================================================================
# Step 1: Build monthly time-series (national + regional + per-station)
# =============================================================================

def build_monthly_series(files, st_list):
    """
    Returns:
      national_ts  : DataFrame [month, mean_bias, std_bias, n_records, n_events]
      regional_ts  : DataFrame [month, region, mean_bias, std_bias, n_records]
      station_monthly: DataFrame [station, month, mean_bias, latitude, longitude]
    """
    nat_rows   = []
    reg_rows   = []
    st_rows    = []

    print(f"[07] Building monthly time-series from {len(files)} files...")

    for f in files:
        month = f.stem
        df    = pd.read_csv(f)
        df    = pd.merge(df, st_list, on='station', how='inner')
        if df.empty:
            continue
        df['bias'] = df['actual'] - df['pred']

        # ── National ────────────────────────────────────────────────────────
        nat_rows.append({
            'month':     month,
            'mean_bias': df['bias'].mean(),
            'std_bias':  df['bias'].std(),
            'n_records': len(df),
            'n_events':  df['event_id'].nunique(),
        })

        # ── Regional ────────────────────────────────────────────────────────
        for reg, (la0, la1, lo0, lo1) in REGIONS.items():
            sub = df[(df['latitude']  >= la0) & (df['latitude']  <= la1) &
                     (df['longitude'] >= lo0) & (df['longitude'] <= lo1)]
            if len(sub) < 10:
                continue
            reg_rows.append({
                'month':     month,
                'region':    reg,
                'mean_bias': sub['bias'].mean(),
                'std_bias':  sub['bias'].std(),
                'n_records': len(sub),
            })

        # ── Per-station (monthly mean) ───────────────────────────────────
        st_agg = (df.groupby('station')
                    .agg(mean_bias=('bias', 'mean'),
                         latitude= ('latitude',  'first'),
                         longitude=('longitude', 'first'),
                         n=('bias', 'count'))
                    .reset_index())
        st_agg['month'] = month
        st_rows.append(st_agg)

    national_ts    = pd.DataFrame(nat_rows).sort_values('month').reset_index(drop=True)
    regional_ts    = pd.DataFrame(reg_rows).sort_values(['region','month']).reset_index(drop=True)
    station_monthly = pd.concat(st_rows, ignore_index=True)

    print(f"  National months : {len(national_ts)}")
    print(f"  Regional rows   : {len(regional_ts)}")
    print(f"  Station-month   : {len(station_monthly)}")
    return national_ts, regional_ts, station_monthly


# =============================================================================
# Step 2: FFT spectral analysis
# =============================================================================

def fft_analysis(ts: pd.Series, dt_months: float = 1.0) -> dict:
    """
    Compute one-sided power spectrum of monthly time-series.
    Returns dict: {freqs, periods, power, dominant_period, dominant_power}
    """
    y      = ts.values - ts.mean()   # detrend by mean
    n      = len(y)
    yf     = rfft(y)
    power  = (np.abs(yf) ** 2) / n  # normalized power
    freqs  = rfftfreq(n, d=dt_months)

    # Exclude DC (freq=0)
    freqs  = freqs[1:]
    power  = power[1:]
    periods = 1.0 / freqs

    dom_idx = np.argmax(power)
    return {
        'freqs':           freqs,
        'periods':         periods,
        'power':           power,
        'dominant_period': periods[dom_idx],
        'dominant_power':  power[dom_idx],
        'dom_idx':         dom_idx,
    }


def permutation_significance(ts: pd.Series, target_freq_idx: int,
                              n_perm: int = N_PERMUTATIONS,
                              alpha: float = SIGNIFICANCE) -> dict:
    """
    Assess FFT peak significance via permutation test.
    Shuffles the time-series n_perm times and records power at target frequency.
    Returns: {p_value, critical_power, significant}
    """
    y     = ts.values - ts.mean()
    n     = len(y)
    rng   = np.random.default_rng(seed=42)
    obs_power = (np.abs(rfft(y)[1:]) ** 2 / n)[target_freq_idx]

    null_powers = []
    for _ in range(n_perm):
        y_shuf = rng.permutation(y)
        p      = (np.abs(rfft(y_shuf)[1:]) ** 2 / n)[target_freq_idx]
        null_powers.append(p)

    null_powers = np.array(null_powers)
    p_val       = (null_powers >= obs_power).mean()
    crit        = np.percentile(null_powers, 100 * (1 - alpha))

    return {
        'p_value':         float(p_val),
        'critical_power':  float(crit),
        'significant':     bool(p_val < alpha),
        'null_powers':     null_powers,
    }


# =============================================================================
# Step 3: Seasonal ANOVA
# =============================================================================

def seasonal_anova(ts_df: pd.DataFrame) -> dict:
    """
    One-way ANOVA testing whether mean bias differs across 4 seasons.
    Input: DataFrame with columns [month, mean_bias]
    Returns: dict with F, p, eta2, group_stats, tukey_result
    """
    ts_df = ts_df.copy()
    ts_df['month_num'] = ts_df['month'].apply(lambda m: int(m.split('-')[1]))
    ts_df['season']    = ts_df['month_num'].map(SEASON_MAP)

    groups = {s: ts_df.loc[ts_df['season'] == s, 'mean_bias'].values
              for s in SEASON_ORDER}
    arrays = [g for g in groups.values() if len(g) >= 2]

    if len(arrays) < 2:
        return {'F': np.nan, 'p': np.nan, 'eta2': np.nan}

    F, p  = stats.f_oneway(*arrays)
    N     = sum(len(a) for a in arrays)
    k     = len(arrays)
    # eta-squared = SS_between / SS_total
    grand_mean = np.concatenate(arrays).mean()
    ss_between = sum(len(a) * (a.mean() - grand_mean)**2 for a in arrays)
    ss_total   = sum(((a - grand_mean)**2).sum() for a in arrays)
    eta2 = ss_between / ss_total if ss_total > 0 else np.nan

    # Group stats
    group_stats = []
    for s in SEASON_ORDER:
        g = groups[s]
        if len(g) == 0:
            continue
        group_stats.append({
            'season': s, 'n': len(g),
            'mean': g.mean(), 'std': g.std(),
            'ci_lo': g.mean() - 1.96 * g.std() / np.sqrt(len(g)),
            'ci_hi': g.mean() + 1.96 * g.std() / np.sqrt(len(g)),
        })

    # Tukey HSD
    tukey = None
    if HAS_STATSMODELS:
        all_vals     = np.concatenate(arrays)
        all_labels   = np.concatenate([[s] * len(groups[s])
                                       for s in SEASON_ORDER if len(groups[s]) >= 2])
        try:
            tukey = pairwise_tukeyhsd(all_vals, all_labels, alpha=SIGNIFICANCE)
        except Exception:
            pass

    return {
        'F': float(F), 'p': float(p), 'eta2': float(eta2),
        'group_stats': pd.DataFrame(group_stats),
        'tukey': tukey,
        'season_data': groups,
    }


# =============================================================================
# Step 4: Harmonic regression
# =============================================================================

def harmonic_model(t, mu, A1, phi1, A2, phi2):
    """
    Annual + semi-annual harmonic model:
      y(t) = mu + A1*cos(2*pi*t/12 + phi1) + A2*cos(2*pi*t/6 + phi2)
    t in months (0-indexed).
    """
    return (mu
            + A1 * np.cos(2 * np.pi * t / 12 + phi1)
            + A2 * np.cos(2 * np.pi * t / 6  + phi2))


def fit_harmonic(ts: pd.Series) -> dict:
    """
    Fit harmonic model to monthly time-series using nonlinear least squares.
    Returns dict with fitted parameters + R², residuals, fitted curve.
    """
    y = ts.values
    t = np.arange(len(y), dtype=float)

    # Initial guess
    p0 = [y.mean(), 0.05, 0.0, 0.02, 0.0]
    bounds = ([-np.inf, 0, -np.pi, 0, -np.pi],
              [ np.inf, np.inf, np.pi, np.inf, np.pi])

    try:
        popt, pcov = curve_fit(harmonic_model, t, y, p0=p0,
                               bounds=bounds, maxfev=10000)
        perr  = np.sqrt(np.diag(pcov))
        y_fit = harmonic_model(t, *popt)
        ss_res = ((y - y_fit) ** 2).sum()
        ss_tot = ((y - y.mean()) ** 2).sum()
        r2     = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        return {
            'mu':      popt[0], 'mu_err':   perr[0],
            'A1':      popt[1], 'A1_err':   perr[1],
            'phi1':    popt[2], 'phi1_err': perr[2],
            'A2':      popt[3], 'A2_err':   perr[3],
            'phi2':    popt[4], 'phi2_err': perr[4],
            'R2':      r2,
            'y_fit':   y_fit,
            'residuals': y - y_fit,
            'success': True,
        }
    except Exception as e:
        return {
            'mu': y.mean(), 'A1': np.nan, 'phi1': np.nan,
            'A2': np.nan,   'phi2': np.nan, 'R2': np.nan,
            'y_fit': np.full_like(y, y.mean()),
            'residuals': y - y.mean(),
            'success': False, 'error': str(e),
        }


def fit_per_station(station_monthly: pd.DataFrame) -> pd.DataFrame:
    """Fit harmonic model per station. Returns DataFrame of coefficients."""
    rows = []
    for st, grp in station_monthly.groupby('station'):
        grp = grp.sort_values('month').reset_index(drop=True)
        if len(grp) < 12:   # need at least 1 full year
            continue
        res = fit_harmonic(grp['mean_bias'])
        rows.append({
            'station':   st,
            'latitude':  grp['latitude'].iloc[0],
            'longitude': grp['longitude'].iloc[0],
            'n_months':  len(grp),
            **{k: v for k, v in res.items()
               if k not in ('y_fit', 'residuals', 'success', 'error')},
        })
    return pd.DataFrame(rows)


# =============================================================================
# Plotting
# =============================================================================
PAPER_RC = {
    'font.family': 'sans-serif', 'font.size': 10,
    'axes.labelsize': 11, 'axes.titlesize': 12,
    'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'legend.fontsize': 9,
}


def plot_fft(nat_ts, fft_res, perm_res, out_path):
    """Panel: FFT power spectrum with permutation significance band."""
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # ── Left: raw time-series ────────────────────────────────────────
        ax = axes[0]
        months = nat_ts['month'].tolist()
        x      = range(len(months))
        ax.plot(x, nat_ts['mean_bias'], marker='o', color='#e74c3c',
                linewidth=1.8, markersize=4, label='Monthly mean bias')
        ax.axhline(nat_ts['mean_bias'].mean(), color='k', linewidth=0.8,
                   linestyle=':', alpha=0.6, label='Grand mean')
        ax.set_xticks(list(x)[::3])
        ax.set_xticklabels(months[::3], rotation=45, ha='right', fontsize=7.5)
        ax.set_ylabel("Mean Site Bias  [log₁₀]", fontsize=11)
        ax.set_xlabel("Month", fontsize=11)
        ax.set_title("(A)  National Monthly Bias Time-Series", fontsize=12)
        ax.legend(fontsize=9)

        # ── Right: power spectrum ────────────────────────────────────────
        ax2 = axes[1]
        periods = fft_res['periods']
        power   = fft_res['power']

        ax2.semilogy(periods, power, color='#2c3e50', linewidth=1.5,
                     label='Power spectrum')

        # Permutation significance band
        if perm_res is not None:
            null    = perm_res['null_powers']
            crit_95 = np.percentile(null, 95)
            crit_99 = np.percentile(null, 99)
            ax2.axhline(crit_95, color='#e67e22', linewidth=1.2,
                        linestyle='--', label='p=0.05 (permutation)')
            ax2.axhline(crit_99, color='#e74c3c', linewidth=1.2,
                        linestyle='--', label='p=0.01 (permutation)')

        # Mark dominant peak
        dom_i = fft_res['dom_idx']
        ax2.plot(periods[dom_i], power[dom_i], 'r*', markersize=14,
                 zorder=5, label=f"Peak: T={periods[dom_i]:.1f} mo")

        # Mark annual / semi-annual reference lines
        for T, label in [(12, '12 mo\n(annual)'), (6, '6 mo\n(semi-ann)'),
                          (3, '3 mo\n(quarterly)')]:
            if T <= periods.max():
                ax2.axvline(T, color='gray', linewidth=0.8,
                            linestyle=':', alpha=0.7)
                ax2.text(T, power.max() * 0.5, label,
                         ha='center', va='center', fontsize=7.5,
                         color='gray', rotation=90)

        ax2.set_xlabel("Period  [months]", fontsize=11)
        ax2.set_ylabel("Power  [log₁₀² / cycle]", fontsize=11)
        ax2.set_title("(B)  Power Spectral Density", fontsize=12)
        ax2.legend(fontsize=8.5)
        ax2.set_xlim(1, max(periods) + 1)

        p_str = f"p={perm_res['p_value']:.3f}" if perm_res else "N/A"
        sig_str = "significant" if (perm_res and perm_res['significant']) \
                  else "not significant"
        ax2.text(0.98, 0.02,
                 f"Dominant period: {fft_res['dominant_period']:.1f} mo  "
                 f"({p_str}, {sig_str})",
                 transform=ax2.transAxes, fontsize=8,
                 ha='right', va='bottom',
                 bbox=dict(facecolor='white', alpha=0.8, edgecolor='#ccc',
                           boxstyle='round,pad=0.3'))

        plt.tight_layout()
        fig.savefig(out_path, bbox_inches='tight', dpi=300)
        plt.close(fig)
        print(f"  [saved] {out_path.name}")


def plot_anova(nat_ts, anova_res, out_path):
    """Panel: Seasonal box plot + ANOVA statistics."""
    nat_ts = nat_ts.copy()
    nat_ts['month_num'] = nat_ts['month'].apply(lambda m: int(m.split('-')[1]))
    nat_ts['season']    = nat_ts['month_num'].map(SEASON_MAP)
    nat_ts['season_label'] = nat_ts['season'].map(
        dict(zip(SEASON_ORDER, SEASON_LABELS)))

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(14, 6),
                                 gridspec_kw={'width_ratios': [2, 1]})

        # ── Left: box + strip ────────────────────────────────────────────
        ax = axes[0]
        sns.set_style("whitegrid")
        order = SEASON_LABELS
        sns.boxplot(data=nat_ts, x='season_label', y='mean_bias',
                    order=order, palette=SEASON_COLORS,
                    width=0.45, linewidth=1.2,
                    medianprops=dict(color='#2c3e50', linewidth=2),
                    ax=ax)
        sns.stripplot(data=nat_ts, x='season_label', y='mean_bias',
                      order=order, color='#2c3e50', alpha=0.6,
                      size=5, jitter=True, ax=ax)
        ax.axhline(0, color='k', linewidth=0.8, linestyle=':', alpha=0.5)

        # ANOVA annotation
        F, p  = anova_res['F'], anova_res['p']
        eta2  = anova_res['eta2']
        p_fmt = f"{p:.3e}" if p < 0.001 else f"{p:.4f}"
        ax.text(0.98, 0.98,
                f"One-way ANOVA\nF = {F:.3f},  p = {p_fmt}\nη² = {eta2:.4f}",
                transform=ax.transAxes, fontsize=9,
                va='top', ha='right',
                bbox=dict(facecolor='white', alpha=0.85, edgecolor='#ccc',
                          boxstyle='round,pad=0.4'))
        ax.set_xlabel("Season", fontsize=11)
        ax.set_ylabel("Monthly Mean Site Bias  [log₁₀]", fontsize=11)
        ax.set_title("(A)  Seasonal Distribution of Site Bias", fontsize=12)

        # ── Right: group mean ± CI bar chart ────────────────────────────
        ax2    = axes[1]
        gs_df  = anova_res['group_stats']
        y_pos  = range(len(gs_df))
        ax2.barh(list(y_pos), gs_df['mean'],
                 xerr=[gs_df['mean'] - gs_df['ci_lo'],
                       gs_df['ci_hi'] - gs_df['mean']],
                 color=SEASON_COLORS[:len(gs_df)], alpha=0.75,
                 height=0.55,
                 error_kw=dict(elinewidth=1.5, capsize=4, ecolor='#2c3e50'))
        ax2.axvline(0, color='k', linewidth=0.8, linestyle=':', alpha=0.5)
        ax2.set_yticks(list(y_pos))
        ax2.set_yticklabels(gs_df['season'].tolist())
        ax2.set_xlabel("Mean Site Bias  [log₁₀]", fontsize=10)
        ax2.set_title("Mean ± 95% CI", fontsize=10)
        ax2.invert_yaxis()

        for i, row in enumerate(gs_df.itertuples()):
            ax2.text(row.mean + 0.001, i, f"{row.mean:+.4f}",
                     va='center', fontsize=8.5, color='#2c3e50')

        plt.tight_layout()
        fig.savefig(out_path, bbox_inches='tight', dpi=300)
        plt.close(fig)
        print(f"  [saved] {out_path.name}")


def plot_harmonic_fit(nat_ts, harm_res, regional_ts, out_path):
    """Panel: National + regional time-series with harmonic model overlay."""
    with plt.rc_context(PAPER_RC):
        n_rows = 1 + len(REGIONS)
        fig, axes = plt.subplots(n_rows, 1,
                                 figsize=(16, 3.5 * n_rows),
                                 sharex=False)

        def _plot_one(ax, ts_df, title, color, harm):
            months = ts_df['month'].tolist()
            x      = np.arange(len(months))
            y      = ts_df['mean_bias'].values

            ax.fill_between(x,
                            y - ts_df.get('std_bias', pd.Series([0]*len(x))).values,
                            y + ts_df.get('std_bias', pd.Series([0]*len(x))).values,
                            color=color, alpha=0.12, label='±1σ')
            ax.plot(x, y, marker='o', color=color, linewidth=1.8,
                    markersize=3.5, label='Monthly mean bias', zorder=3)
            ax.axhline(0, color='k', linewidth=0.6, linestyle=':', alpha=0.5)

            if harm['success']:
                ax.plot(x, harm['y_fit'], '--', color='#2c3e50',
                        linewidth=1.8, alpha=0.85,
                        label=f"Harmonic fit  R²={harm['R2']:.3f}")
                # Annotate amplitudes
                ann = (f"A₁={harm['A1']:.4f}±{harm['A1_err']:.4f}  "
                       f"A₂={harm['A2']:.4f}±{harm['A2_err']:.4f}")
                ax.text(0.99, 0.95, ann, transform=ax.transAxes,
                        fontsize=7.5, va='top', ha='right',
                        bbox=dict(facecolor='white', alpha=0.8,
                                  edgecolor='#ccc', boxstyle='round,pad=0.3'))

            ax.set_xticks(list(x)[::3])
            ax.set_xticklabels(months[::3], rotation=40, ha='right', fontsize=7)
            ax.set_ylabel("Bias [log₁₀]", fontsize=9)
            ax.set_title(title, fontsize=10, pad=4)
            ax.legend(fontsize=8, loc='upper left', ncol=3)

        # National
        _plot_one(axes[0], nat_ts,
                  "National Monthly Bias + Harmonic Fit",
                  "#e74c3c",
                  fit_harmonic(nat_ts['mean_bias']))

        # Regional
        for i, (reg, color) in enumerate(zip(REGIONS.keys(), REGION_COLORS)):
            sub = regional_ts[regional_ts['region'] == reg].sort_values('month')
            if sub.empty:
                axes[i+1].text(0.5, 0.5, f"{reg}: no data",
                               ha='center', va='center',
                               transform=axes[i+1].transAxes)
                axes[i+1].set_title(f"Region: {reg}", fontsize=10)
                continue
            harm = fit_harmonic(sub['mean_bias'])
            _plot_one(axes[i+1], sub,
                      f"Region: {reg}  (n={sub['n_records'].sum():,} records)",
                      color, harm)

        fig.suptitle(
            f"Seasonal Harmonic Decomposition of GMM Site Bias\n"
            f"Annual (T=12 mo) + Semi-annual (T=6 mo) Components  "
            f"({START_MONTH} → {END_MONTH})",
            fontsize=13, fontweight='bold', y=1.01
        )
        plt.tight_layout(pad=2.0)
        fig.savefig(out_path, bbox_inches='tight', dpi=300)
        plt.close(fig)
        print(f"  [saved] {out_path.name}")


def plot_spatial_amplitude(coeff_df: pd.DataFrame, out_path: Path):
    """Map of annual harmonic amplitude A1 per station."""
    valid = coeff_df.dropna(subset=['A1', 'latitude', 'longitude'])
    if valid.empty:
        print("  [skip] Spatial amplitude map: no valid stations.")
        return

    with plt.rc_context(PAPER_RC):
        if HAS_CARTOPY:
            fig  = plt.figure(figsize=(13, 11))
            ax   = plt.axes(projection=ccrs.PlateCarree())
            ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX])
            ax.add_feature(cfeature.OCEAN,     facecolor='#d6eaf8', zorder=1)
            ax.add_feature(cfeature.LAND,      facecolor='#f0ede8', zorder=1)
            ax.add_feature(cfeature.COASTLINE, linewidth=0.7, zorder=4)
            ax.gridlines(draw_labels=True, linewidth=0.3, color='gray',
                         alpha=0.5, linestyle='--')
            sc = ax.scatter(
                valid['longitude'], valid['latitude'],
                c=valid['A1'], cmap='YlOrRd',
                vmin=0, vmax=valid['A1'].quantile(0.95),
                s=30, alpha=0.85, edgecolors='k', linewidths=0.3,
                transform=ccrs.PlateCarree(), zorder=5
            )
            transform_kw = dict(transform=ccrs.PlateCarree())
        else:
            fig, ax = plt.subplots(figsize=(11, 9))
            sc = ax.scatter(
                valid['longitude'], valid['latitude'],
                c=valid['A1'], cmap='YlOrRd',
                vmin=0, vmax=valid['A1'].quantile(0.95),
                s=30, alpha=0.85, edgecolors='k', linewidths=0.3
            )
            ax.set_xlabel("Longitude [°E]")
            ax.set_ylabel("Latitude [°N]")
            ax.set_xlim(LON_MIN, LON_MAX)
            ax.set_ylim(LAT_MIN, LAT_MAX)
            transform_kw = {}

        cbar = plt.colorbar(sc, ax=ax, pad=0.03, aspect=35, shrink=0.85)
        cbar.set_label("Annual Amplitude  A₁  [log₁₀]", fontsize=10)
        ax.set_title(
            f"Spatial Distribution of Annual Harmonic Amplitude  (A₁)\n"
            f"n = {len(valid)} stations  |  "
            f"mean A₁ = {valid['A1'].mean():.4f} log₁₀  |  "
            f"max A₁ = {valid['A1'].max():.4f} log₁₀",
            fontsize=12, pad=8
        )

        plt.tight_layout()
        fig.savefig(out_path, bbox_inches='tight', dpi=300)
        plt.close(fig)
        print(f"  [saved] {out_path.name}")


def plot_panel(nat_ts, fft_res, perm_res, anova_res,
               harm_nat, coeff_df, out_path):
    """
    5-panel publication figure:
      (A) Time-series + harmonic overlay
      (B) Power spectrum + permutation CI
      (C) Seasonal box plots + ANOVA
      (D) Annual amplitude A1 histogram
      (E) A1 vs latitude scatter (latitudinal gradient)
    """
    nat_ts = nat_ts.copy()
    nat_ts['month_num'] = nat_ts['month'].apply(lambda m: int(m.split('-')[1]))
    nat_ts['season']    = nat_ts['month_num'].map(SEASON_MAP)

    with plt.rc_context(PAPER_RC):
        fig = plt.figure(figsize=(20, 16))
        gs  = gridspec.GridSpec(3, 3,
                                figure=fig,
                                hspace=0.42, wspace=0.35,
                                left=0.06, right=0.97,
                                top=0.92, bottom=0.07)

        # ── (A) Time-series + harmonic  [top, full width] ────────────────
        ax_a = fig.add_subplot(gs[0, :])
        months = nat_ts['month'].tolist()
        x      = np.arange(len(months))
        y      = nat_ts['mean_bias'].values

        for s, c in zip(SEASON_ORDER, SEASON_COLORS):
            idx      = (nat_ts['season'] == s).values  # bool array len=31
            x_season = x[idx]                          # x positions for season
            y_season = y[idx]                          # bias values for season
            ax_a.bar(x_season, y_season,
                     color=c, alpha=0.25, width=1.0,
                     label=s if s in ['DJF', 'JJA'] else '_nolegend_')

        ax_a.plot(x, y, marker='o', color='#2c3e50', linewidth=1.8,
                  markersize=4, zorder=3, label='Monthly mean bias')
        if harm_nat['success']:
            ax_a.plot(x, harm_nat['y_fit'], '--', color='#e74c3c',
                      linewidth=2.2, alpha=0.9,
                      label=f"Harmonic fit  R²={harm_nat['R2']:.3f}")
        ax_a.axhline(0, color='k', linewidth=0.7, linestyle=':', alpha=0.5)
        ax_a.set_xticks(list(x)[::2])
        ax_a.set_xticklabels(months[::2], rotation=45, ha='right', fontsize=8)
        ax_a.set_ylabel("Mean Site Bias  [log₁₀]", fontsize=11)
        ax_a.set_title("(A)  National Monthly Bias with Harmonic Decomposition",
                       fontsize=12)
        ax_a.legend(fontsize=9, ncol=4, loc='upper right')

        # ── (B) Power spectrum  [middle-left] ────────────────────────────
        ax_b = fig.add_subplot(gs[1, 0])
        periods = fft_res['periods']
        power   = fft_res['power']
        ax_b.semilogy(periods, power, color='#2c3e50', linewidth=1.5)
        if perm_res:
            ax_b.axhline(np.percentile(perm_res['null_powers'], 95),
                         color='#e67e22', linestyle='--', linewidth=1.0,
                         label='p=0.05')
            ax_b.axhline(np.percentile(perm_res['null_powers'], 99),
                         color='#e74c3c', linestyle='--', linewidth=1.0,
                         label='p=0.01')
        dom_i = fft_res['dom_idx']
        ax_b.plot(periods[dom_i], power[dom_i], 'r*', markersize=12, zorder=5,
                  label=f"T={periods[dom_i]:.1f} mo")
        for T in [12, 6, 3]:
            if T <= periods.max():
                ax_b.axvline(T, color='gray', linewidth=0.7,
                             linestyle=':', alpha=0.6)
        ax_b.set_xlabel("Period [months]", fontsize=10)
        ax_b.set_ylabel("Power", fontsize=10)
        ax_b.set_title("(B)  Power Spectrum", fontsize=11)
        ax_b.legend(fontsize=8)

        # ── (C) Seasonal box  [middle-center] ────────────────────────────
        ax_c = fig.add_subplot(gs[1, 1])
        nat_ts['season_label'] = nat_ts['season'].map(
            dict(zip(SEASON_ORDER, SEASON_LABELS)))
        sns.boxplot(data=nat_ts, x='season_label', y='mean_bias',
                    order=SEASON_LABELS, palette=SEASON_COLORS,
                    width=0.5, linewidth=1.0,
                    medianprops=dict(color='#2c3e50', linewidth=2),
                    ax=ax_c)
        sns.stripplot(data=nat_ts, x='season_label', y='mean_bias',
                      order=SEASON_LABELS, color='#2c3e50',
                      alpha=0.5, size=4, jitter=True, ax=ax_c)
        ax_c.axhline(0, color='k', linewidth=0.6, linestyle=':', alpha=0.5)
        F, p = anova_res['F'], anova_res['p']
        p_fmt = f"{p:.3e}" if p < 0.001 else f"{p:.4f}"
        ax_c.text(0.98, 0.98,
                  f"ANOVA: F={F:.2f}\np={p_fmt}\nη²={anova_res['eta2']:.4f}",
                  transform=ax_c.transAxes, fontsize=8,
                  va='top', ha='right',
                  bbox=dict(facecolor='white', alpha=0.85, edgecolor='#ccc',
                            boxstyle='round,pad=0.3'))
        ax_c.set_xlabel("Season", fontsize=10)
        ax_c.set_ylabel("Bias [log₁₀]", fontsize=10)
        ax_c.set_title("(C)  Seasonal Distribution", fontsize=11)

        # ── (D) A1 histogram  [middle-right] ────────────────────────────
        ax_d = fig.add_subplot(gs[1, 2])
        valid_a1 = coeff_df['A1'].dropna()
        if len(valid_a1) > 0:
            ax_d.hist(valid_a1, bins=40, color='#e67e22', alpha=0.7,
                      edgecolor='white')
            ax_d.axvline(valid_a1.mean(), color='#c0392b', linewidth=1.8,
                         linestyle='--',
                         label=f"Mean={valid_a1.mean():.4f}")
            ax_d.axvline(valid_a1.median(), color='#8e44ad', linewidth=1.5,
                         linestyle=':',
                         label=f"Median={valid_a1.median():.4f}")
            ax_d.legend(fontsize=8)
        ax_d.set_xlabel("Annual Amplitude  A₁  [log₁₀]", fontsize=10)
        ax_d.set_ylabel("Station Count", fontsize=10)
        ax_d.set_title("(D)  Distribution of A₁ Across Stations", fontsize=11)

        # ── (E) A1 vs latitude  [bottom, full width] ────────────────────
        ax_e = fig.add_subplot(gs[2, :])
        valid = coeff_df.dropna(subset=['A1', 'latitude'])
        if len(valid) > 0:
            sc = ax_e.scatter(valid['latitude'], valid['A1'],
                              c=valid['longitude'], cmap='viridis',
                              s=20, alpha=0.6, edgecolors='none')
            plt.colorbar(sc, ax=ax_e, label='Longitude [°E]',
                         shrink=0.7, aspect=25, pad=0.01)
            # Latitude regression
            m, b, r, p_r, _ = stats.linregress(valid['latitude'], valid['A1'])
            x_lat = np.linspace(valid['latitude'].min(),
                                valid['latitude'].max(), 100)
            ax_e.plot(x_lat, m * x_lat + b, 'r-', linewidth=2,
                      label=f"y={m:.5f}x+{b:.4f}  r={r:.3f}  p={p_r:.3f}")
            ax_e.legend(fontsize=9)
        ax_e.set_xlabel("Latitude [°N]", fontsize=11)
        ax_e.set_ylabel("Annual Amplitude  A₁  [log₁₀]", fontsize=11)
        ax_e.set_title(
            "(E)  Latitudinal Gradient of Annual Amplitude  "
            "(color = longitude)",
            fontsize=11
        )

        fig.suptitle(
            "Seasonal Modulation of Seismic GMM Site Bias across Japan\n"
            f"N = 29M records  |  773 stations  |  "
            f"{START_MONTH} → {END_MONTH}",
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
    files   = get_files()
    if not files:
        print(f"[07] No CSV files for {START_MONTH}–{END_MONTH}")
        return

    try:
        st_list = load_station_list()

        # ── Step 1: monthly time-series ────────────────────────────────
        nat_ts, regional_ts, station_monthly = build_monthly_series(
            files, st_list)

        # ── Step 2: FFT ────────────────────────────────────────────────
        print("\n[07] Running FFT analysis...")
        fft_res  = fft_analysis(nat_ts['mean_bias'])
        dom_idx  = fft_res['dom_idx']
        print(f"  Dominant period : {fft_res['dominant_period']:.2f} months")

        print(f"  Running permutation test (n={N_PERMUTATIONS})...")
        perm_res = permutation_significance(
            nat_ts['mean_bias'], dom_idx, n_perm=N_PERMUTATIONS)
        print(f"  Permutation p   : {perm_res['p_value']:.4f}  "
              f"({'significant' if perm_res['significant'] else 'not significant'})")

        # ── Step 3: Seasonal ANOVA ─────────────────────────────────────
        print("\n[07] Running seasonal ANOVA...")
        anova_res = seasonal_anova(nat_ts)
        print(f"  F={anova_res['F']:.3f}  p={anova_res['p']:.4e}  "
              f"eta2={anova_res['eta2']:.4f}")
        if anova_res.get('tukey'):
            print(f"  Tukey HSD:\n{anova_res['tukey'].summary()}")

        # ── Step 4: Harmonic regression ────────────────────────────────
        print("\n[07] Fitting harmonic models...")
        harm_nat = fit_harmonic(nat_ts['mean_bias'])
        if harm_nat['success']:
            print(f"  National: A1={harm_nat['A1']:.4f}±{harm_nat['A1_err']:.4f}  "
                  f"A2={harm_nat['A2']:.4f}±{harm_nat['A2_err']:.4f}  "
                  f"R2={harm_nat['R2']:.4f}")
        else:
            print(f"  National harmonic fit failed.")

        print("  Fitting per-station harmonic models...")
        coeff_df = fit_per_station(station_monthly)
        print(f"  Fitted {len(coeff_df)} stations")

        # ── Save stats CSV ──────────────────────────────────────────────
        stats_rows = [
            {'metric': 'FFT_dominant_period_months',
             'value': fft_res['dominant_period']},
            {'metric': 'FFT_dominant_power',
             'value': fft_res['dominant_power']},
            {'metric': 'FFT_permutation_p',
             'value': perm_res['p_value']},
            {'metric': 'ANOVA_F',       'value': anova_res['F']},
            {'metric': 'ANOVA_p',       'value': anova_res['p']},
            {'metric': 'ANOVA_eta2',    'value': anova_res['eta2']},
            {'metric': 'Harmonic_A1',   'value': harm_nat.get('A1', np.nan)},
            {'metric': 'Harmonic_A1_err', 'value': harm_nat.get('A1_err', np.nan)},
            {'metric': 'Harmonic_A2',   'value': harm_nat.get('A2', np.nan)},
            {'metric': 'Harmonic_A2_err', 'value': harm_nat.get('A2_err', np.nan)},
            {'metric': 'Harmonic_R2',   'value': harm_nat.get('R2', np.nan)},
            {'metric': 'Station_A1_mean',   'value': coeff_df['A1'].mean()},
            {'metric': 'Station_A1_median', 'value': coeff_df['A1'].median()},
            {'metric': 'Station_A1_max',    'value': coeff_df['A1'].max()},
        ]
        pd.DataFrame(stats_rows).to_csv(
            OUTPUT_DIR / "07_seasonal_stats.csv", index=False)
        coeff_df.drop(columns=['y_fit','residuals'], errors='ignore').to_csv(
            OUTPUT_DIR / "harmonic_coefficients.csv", index=False)
        print(f"\n[07] Stats CSVs saved.")

        # ── Figures ────────────────────────────────────────────────────
        print("\n[07] Generating figures...")
        plot_fft(nat_ts, fft_res, perm_res,
                 OUTPUT_DIR / "07_fft_spectrum.pdf")
        plot_anova(nat_ts, anova_res,
                   OUTPUT_DIR / "07_seasonal_anova.pdf")
        plot_harmonic_fit(nat_ts, harm_nat, regional_ts,
                          OUTPUT_DIR / "07_harmonic_fit.pdf")
        plot_spatial_amplitude(coeff_df,
                               OUTPUT_DIR / "07_seasonal_spatial_map.pdf")
        plot_panel(nat_ts, fft_res, perm_res, anova_res,
                   harm_nat, coeff_df,
                   OUTPUT_DIR / "07_seasonal_panel.pdf")

        # ── Manuscript summary ──────────────────────────────────────────
        print("\n" + "="*60)
        print("[07] MANUSCRIPT SUMMARY")
        print("="*60)
        print(f"  Analysis period      : {START_MONTH} – {END_MONTH}  "
              f"({len(nat_ts)} months)")
        print(f"\n  FFT:")
        print(f"    Dominant period    : {fft_res['dominant_period']:.1f} months")
        print(f"    Permutation p      : {perm_res['p_value']:.4f}")
        print(f"\n  Seasonal ANOVA:")
        print(f"    F = {anova_res['F']:.3f},  "
              f"p = {anova_res['p']:.3e},  "
              f"η² = {anova_res['eta2']:.4f}")
        if anova_res.get('group_stats') is not None:
            print(anova_res['group_stats'].to_string(index=False))
        print(f"\n  Harmonic regression (national):")
        if harm_nat['success']:
            print(f"    μ  = {harm_nat['mu']:.4f} ± {harm_nat['mu_err']:.4f}")
            print(f"    A1 = {harm_nat['A1']:.4f} ± {harm_nat['A1_err']:.4f}  "
                  f"(annual)")
            print(f"    A2 = {harm_nat['A2']:.4f} ± {harm_nat['A2_err']:.4f}  "
                  f"(semi-annual)")
            print(f"    R² = {harm_nat['R2']:.4f}")
        print(f"\n  Per-station A1 (annual amplitude):")
        print(f"    n stations = {len(coeff_df)}")
        print(f"    mean  = {coeff_df['A1'].mean():.4f}")
        print(f"    max   = {coeff_df['A1'].max():.4f}")
        print(f"    >0.05 = {(coeff_df['A1'] > 0.05).sum()} stations")
        print("="*60)

    finally:
        for s in [SNAP_ST, SNAP_EV]:
            if s.exists():
                s.unlink()


if __name__ == "__main__":
    main()
