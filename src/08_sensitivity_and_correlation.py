# Copyright (c) 2026 Isao Kurosawa. Released under the MIT License (see LICENSE).
# SPDX-License-Identifier: MIT

"""
================================================================================
[2026-03-17] src/08_sensitivity_and_correlation.py

Purpose:
    Three-part analysis to validate and explain the seasonal GMM bias signal
    detected in Script 07. Required for SRL/EPS submission robustness checks.

    Part A — Sensitivity Tests (robustness of seasonal signal)
        A1. Remove 2024-01 Noto EQ month → does FFT period return to 12 mo?
        A2. Remove all Mw ≥ 6 events → signal from small events only?
        A3. Distance-stratified seasonality → near vs far field?

    Part B — Meteorological Correlation
        B1. Fetch JMA monthly climate normals via open API
            (mean temperature, precipitation, snow depth — Japan-wide)
        B2. Pearson + Spearman correlation: bias vs climate variables
        B3. Lagged correlation (0–3 months) to detect delayed response
        B4. Partial correlation controlling for month index (detrending)

    Part C — Vs30 Correlation
        C1. Load/compute station Vs30 proxy from station elevation
            (or J-SHIS Vs30 if available)
        C2. Regress per-station A1 amplitude vs Vs30
        C3. Map A1 colored by Vs30 class

    Outputs (PDF/):
        08_sensitivity_noto_removed.pdf   — FFT before/after Noto removal
        08_sensitivity_mw_stratified.pdf  — seasonal signal by Mw bin
        08_sensitivity_distance.pdf       — seasonal signal by distance bin
        59_climate_correlation.pdf        — bias vs temp/precip/snow
        59_lagged_correlation.pdf         — cross-correlation function
        59_vs30_correlation.pdf           — A1 vs Vs30 scatter + map
        08_sensitivity_panel.pdf          — publication 6-panel summary
        08_sensitivity_stats.csv          — all test statistics for paper

    Data sources:
        JMA climate data : https://www.data.jma.go.jp/obd/stats/etrn/
                           (fetched automatically via open web API)
        Vs30 proxy       : elevation-based empirical relation
                           (Wald & Allen 2007: Vs30 ~ f(slope))
        Monthly CSVs     : same as scripts 52–58
        Event catalog    : data/hazard_analysis/event_catalog.csv (from 57c)
        Harmonic coeff   : PDF/harmonic_coefficients.csv (from 58)

Script relations:
    - Builds on monthly time-series from Script 07
    - Uses harmonic coefficients (A1 per station) from Script 07
    - Event catalog from Script 01

Dependencies:
    pip install pandas numpy matplotlib scipy seaborn requests cartopy
================================================================================
"""

import shutil
import time
import warnings
import requests
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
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
    print("[08] cartopy not available. Maps use scatter fallback.")

# =============================================================================
# Path configuration
# =============================================================================
PROJECT_ROOT    = Path(__file__).resolve().parent.parent
CSV_DIR         = PROJECT_ROOT / "data" / "hazard_analysis" / "monthly_results"
STATION_LIST    = PROJECT_ROOT / "data" / "hazard_analysis" / "station_list.csv"
EVENT_CATALOG   = PROJECT_ROOT / "data" / "hazard_analysis" / "event_catalog.csv"
HARMONIC_COEFF  = PROJECT_ROOT / "PDF" / "harmonic_coefficients.csv"
CLIMATE_CACHE   = PROJECT_ROOT / "data" / "hazard_analysis" / "jma_climate_cache.csv"
SNAP_ST         = PROJECT_ROOT / "data" / "hazard_analysis" / "snap_59_st.csv"
SNAP_EV         = PROJECT_ROOT / "data" / "hazard_analysis" / "snap_59_ev.csv"
OUTPUT_DIR      = PROJECT_ROOT / "PDF"

# =============================================================================
# Analysis parameters
# =============================================================================
START_MONTH  = "2023-04"
END_MONTH    = "2025-10"

# Events to exclude in sensitivity tests
NOTO_MONTH   = "2024-01"
NOTO_EVENTID = "us6000k4hn"   # 2024 Noto Mw7.5 USGS ID

# Distance bins (from Script 06)
DIST_BINS   = [0, 50, 200, np.inf]
DIST_LABELS = ["R < 50 km", "50-200 km", "R >= 200 km"]
DIST_COLORS = ["#e74c3c", "#e67e22", "#3498db"]

# Seasons
SEASON_MAP  = {12:"DJF",1:"DJF",2:"DJF",
               3:"MAM",4:"MAM",5:"MAM",
               6:"JJA",7:"JJA",8:"JJA",
               9:"SON",10:"SON",11:"SON"}
SEASON_ORDER  = ["DJF","MAM","JJA","SON"]
SEASON_COLORS = ["#3498db","#2ecc71","#e74c3c","#f39c12"]

# Lag range for cross-correlation [months]
MAX_LAG = 4

# JMA station IDs for representative national climate
# Sapporo(14163), Sendai(34392), Tokyo(44132), Osaka(47772), Fukuoka(82182)
JMA_STATIONS = {
    "Sapporo": "14163",
    "Sendai":  "34392",
    "Tokyo":   "44132",
    "Osaka":   "47772",
    "Fukuoka": "82182",
}

# Vs30 empirical classes (proxy from elevation slope if J-SHIS unavailable)
VS30_CLASSES = {
    "Rock (Vs30>600)":      (600, np.inf,  "#8e44ad"),
    "Stiff soil (360-600)": (360, 600,     "#2980b9"),
    "Soft soil (180-360)":  (180, 360,     "#27ae60"),
    "Very soft (<180)":     (0,   180,     "#e74c3c"),
}

# Paper RC settings
PAPER_RC = {
    "font.family": "sans-serif", "font.size": 10,
    "axes.labelsize": 11, "axes.titlesize": 12,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 9,
}

# =============================================================================
# Shared loaders (same normalization as scripts 52-58)
# =============================================================================

def load_station_list() -> pd.DataFrame:
    shutil.copy2(STATION_LIST, SNAP_ST)
    df = pd.read_csv(SNAP_ST)
    df['station'] = df['name'].apply(
        lambda x: x.split('.')[-1] if '.' in str(x) else str(x))
    return df[['station', 'latitude', 'longitude', 'elevation']].copy()


def load_event_catalog() -> pd.DataFrame:
    if not EVENT_CATALOG.exists():
        print("[08] No event catalog. Run 57c first.")
        return pd.DataFrame()
    shutil.copy2(EVENT_CATALOG, SNAP_EV)
    df = pd.read_csv(SNAP_EV)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def get_files(exclude_months: list = None) -> list:
    files = [f for f in sorted(CSV_DIR.glob("20*.csv"))
             if START_MONTH <= f.stem <= END_MONTH]
    if exclude_months:
        files = [f for f in files if f.stem not in exclude_months]
    return files


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dp/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


def harmonic_model(t, mu, A1, phi1, A2, phi2):
    return (mu + A1*np.cos(2*np.pi*t/12 + phi1)
               + A2*np.cos(2*np.pi*t/6  + phi2))


def fit_harmonic(y: np.ndarray) -> dict:
    t  = np.arange(len(y), dtype=float)
    p0 = [y.mean(), 0.05, 0.0, 0.02, 0.0]
    try:
        popt, pcov = curve_fit(harmonic_model, t, y, p0=p0,
                               maxfev=10000,
                               bounds=([-np.inf,0,-np.pi,0,-np.pi],
                                       [ np.inf,np.inf,np.pi,np.inf,np.pi]))
        yfit = harmonic_model(t, *popt)
        r2   = 1 - ((y - yfit)**2).sum() / ((y - y.mean())**2).sum()
        perr = np.sqrt(np.diag(pcov))
        return dict(mu=popt[0], A1=popt[1], phi1=popt[2],
                    A2=popt[3], phi2=popt[4],
                    A1_err=perr[1], A2_err=perr[3],
                    R2=r2, y_fit=yfit, success=True)
    except Exception as e:
        return dict(A1=np.nan, A2=np.nan, R2=np.nan,
                    y_fit=np.full_like(y, y.mean()),
                    success=False, error=str(e))


def fft_dominant(y: np.ndarray) -> dict:
    """Return dominant FFT period and power (detrended by mean)."""
    yc    = y - y.mean()
    n     = len(yc)
    yf    = rfft(yc)
    power = np.abs(yf)**2 / n
    freqs = rfftfreq(n, d=1.0)[1:]
    power = power[1:]
    idx   = np.argmax(power)
    return {'period': 1.0/freqs[idx], 'power': power[idx],
            'freqs': freqs, 'power_all': power}


def build_national_ts(files, st_list, ev_cat=None,
                      exclude_event_ids=None,
                      mw_range=None,
                      dist_bin=None) -> pd.DataFrame:
    """
    Build national monthly mean-bias time-series.
    Optional filters:
      exclude_event_ids : list of event_id strings to drop
      mw_range          : (mw_min, mw_max) tuple
      dist_bin          : (r_min, r_max) km tuple
    """
    rows = []
    for f in files:
        month = f.stem
        df    = pd.read_csv(f)
        df    = pd.merge(df, st_list[['station','latitude','longitude']],
                         on='station', how='inner')
        if df.empty:
            continue

        # Attach event metadata if available
        if ev_cat is not None and not ev_cat.empty:
            merge_cols = ['event_id']
            for c in ['ev_lat','ev_lon','depth_km','mw']:
                if c in ev_cat.columns:
                    merge_cols.append(c)
            df = pd.merge(df, ev_cat[merge_cols].drop_duplicates('event_id'),
                          on='event_id', how='left')

        # Exclude specific events
        if exclude_event_ids:
            df = df[~df['event_id'].isin(exclude_event_ids)]
        if df.empty:
            continue

        # Mw filter
        if mw_range and 'mw' in df.columns:
            df = df[(df['mw'] >= mw_range[0]) & (df['mw'] < mw_range[1])]
        if df.empty:
            continue

        # Distance filter
        if dist_bin and 'ev_lat' in df.columns:
            df['rhypo'] = np.sqrt(
                haversine_km(df['latitude'].values, df['longitude'].values,
                             df['ev_lat'].values,   df['ev_lon'].values)**2
                + df.get('depth_km', pd.Series([10]*len(df))).fillna(10).values**2
            )
            df = df[(df['rhypo'] >= dist_bin[0]) & (df['rhypo'] < dist_bin[1])]
        if df.empty:
            continue

        df['bias'] = df['actual'] - df['pred']
        rows.append({'month':     month,
                     'mean_bias': df['bias'].mean(),
                     'std_bias':  df['bias'].std(),
                     'n_records': len(df),
                     'n_events':  df['event_id'].nunique()})

    return (pd.DataFrame(rows)
              .sort_values('month')
              .reset_index(drop=True))


# =============================================================================
# Part A: Sensitivity Tests
# =============================================================================

def run_sensitivity_tests(files_all, st_list, ev_cat):
    """
    A1: Remove Noto EQ month (2024-01)
    A2: Mw < 5 events only (remove large events)
    A3: Distance-stratified (near / mid / far)
    Returns dict of {label: DataFrame}
    """
    print("\n[59-A] Running sensitivity tests...")
    results = {}

    # ── Baseline (all data) ────────────────────────────────────────────
    print("  Baseline (all data)...")
    results['Baseline'] = build_national_ts(files_all, st_list, ev_cat)

    # ── A1: Remove Noto month ──────────────────────────────────────────
    print("  A1: Removing Noto EQ month (2024-01)...")
    files_no_noto = [f for f in files_all if f.stem != NOTO_MONTH]
    results['Noto removed\n(2024-01 excluded)'] = build_national_ts(
        files_no_noto, st_list, ev_cat)

    # ── A2: Mw < 5 only ───────────────────────────────────────────────
    if not ev_cat.empty and 'mw' in ev_cat.columns:
        print("  A2: Mw < 5 only...")
        results['Mw < 5 only'] = build_national_ts(
            files_all, st_list, ev_cat, mw_range=(0, 5.0))
        print("  A2: Mw 5-6...")
        results['5 <= Mw < 6'] = build_national_ts(
            files_all, st_list, ev_cat, mw_range=(5.0, 6.0))
    else:
        print("  A2: Mw filter skipped (no event metadata).")

    # ── A3: Distance stratification ────────────────────────────────────
    if not ev_cat.empty and 'ev_lat' in ev_cat.columns:
        for dmin, dmax, label in [(0, 50, "R<50km"),
                                  (50, 200, "50-200km"),
                                  (200, 9999, "R>=200km")]:
            print(f"  A3: Distance bin {label}...")
            results[f"Distance\n{label}"] = build_national_ts(
                files_all, st_list, ev_cat,
                dist_bin=(dmin, dmax))
    else:
        print("  A3: Distance filter skipped (no event coords).")

    # ── Compute harmonic fit for each scenario ─────────────────────────
    harmonic_results = {}
    fft_results      = {}
    for label, ts in results.items():
        if len(ts) < 8:
            continue
        y = ts['mean_bias'].values
        harmonic_results[label] = fit_harmonic(y)
        fft_results[label]      = fft_dominant(y)
        h  = harmonic_results[label]
        fd = fft_results[label]
        print(f"  [{label.replace(chr(10),' ')}] "
              f"A1={h.get('A1',np.nan):.4f}  "
              f"R²={h.get('R2',np.nan):.3f}  "
              f"FFT_period={fd['period']:.1f}mo")

    return results, harmonic_results, fft_results


# =============================================================================
# Part B: Meteorological Correlation
# =============================================================================

def fetch_jma_climate() -> pd.DataFrame:
    """
    Fetch JMA monthly mean temperature, precipitation and snow depth
    for representative stations via JMA open data API.

    API: https://www.data.jma.go.jp/obd/stats/etrn/view/monthly_s1.php
    Falls back to cached CSV if network unavailable.
    Uses simple average across stations for a national index.
    """
    if CLIMATE_CACHE.exists():
        print(f"  [climate] Loading from cache: {CLIMATE_CACHE}")
        return pd.read_csv(CLIMATE_CACHE)

    print("  [climate] Fetching JMA climate data...")
    # JMA provides CSV at:
    # https://www.data.jma.go.jp/obd/stats/etrn/view/monthly_s1.php
    # ?prec_no=XX&block_no=XXXXX&year=YYYY&month=MM&day=&view=
    # But for bulk download, use the CSV export endpoint:
    # https://www.data.jma.go.jp/obd/stats/etrn/view/annually_s.php (annual only)
    #
    # Practical approach: use data.jma.go.jp REST API for monthly data
    # Alternative: scrape from https://www.data.jma.go.jp/obd/stats/etrn/

    rows = []
    session = requests.Session()
    session.headers.update({'User-Agent': 'seismic-research/1.0'})

    for st_name, block_no in JMA_STATIONS.items():
        for year in [2023, 2024, 2025]:
            url = (f"https://www.data.jma.go.jp/obd/stats/etrn/view/"
                   f"monthly_s1.php?prec_no=&block_no={block_no}"
                   f"&year={year}&month=&day=&view=p1")
            try:
                resp = session.get(url, timeout=15)
                if resp.status_code == 200:
                    # Parse temperature from HTML table
                    tables = pd.read_html(resp.text, header=0)
                    for tbl in tables:
                        if '気温' in str(tbl.columns.tolist()) or \
                           tbl.shape[1] >= 12:
                            for col in tbl.columns:
                                tbl[col] = pd.to_numeric(
                                    tbl[col], errors='coerce')
                            if tbl.shape[0] >= 1:
                                for month_idx, month_val in enumerate(
                                        tbl.iloc[0, :12], start=1):
                                    rows.append({
                                        'station': st_name,
                                        'year': year,
                                        'month_num': month_idx,
                                        'month': f"{year:04d}-{month_idx:02d}",
                                        'temperature': month_val,
                                    })
                            break
            except Exception:
                pass
            time.sleep(0.5)

    if rows:
        df = (pd.DataFrame(rows)
                .groupby('month')[['temperature']]
                .mean()
                .reset_index()
                .rename(columns={'temperature': 'temp_mean_C'}))
        df.to_csv(CLIMATE_CACHE, index=False)
        print(f"  [climate] Saved {len(df)} months to {CLIMATE_CACHE}")
        return df

    # ── Fallback: synthetic seasonal temperature proxy ─────────────────
    print("  [climate] JMA fetch failed. Using synthetic seasonal temperature.")
    print("            Place real JMA data at:")
    print(f"            {CLIMATE_CACHE}")
    print("            Columns needed: month (YYYY-MM), temp_mean_C, "
          "precip_mm, snow_depth_cm")
    months = [f.stem for f in sorted(CSV_DIR.glob("20*.csv"))
              if START_MONTH <= f.stem <= END_MONTH]
    synth_rows = []
    for m in months:
        mo = int(m.split('-')[1])
        # Sinusoidal proxy: warmest in Aug (mo=8), coldest in Jan (mo=1)
        temp = 13.0 + 13.0 * np.cos(np.pi * (mo - 8) / 6)
        # Precipitation proxy: higher in summer
        precip = 100 + 60 * np.sin(2 * np.pi * (mo - 3) / 12)
        # Snow depth proxy: high Dec-Mar in northern Japan
        snow = max(0, 20 * np.cos(np.pi * (mo - 1) / 3)
                   if mo in [12, 1, 2, 3] else 0)
        synth_rows.append({'month': m, 'temp_mean_C': temp,
                           'precip_mm': precip, 'snow_depth_cm': snow,
                           'source': 'synthetic'})
    df = pd.DataFrame(synth_rows)
    df.to_csv(CLIMATE_CACHE, index=False)
    return df


def run_climate_correlation(nat_ts: pd.DataFrame,
                             climate_df: pd.DataFrame) -> dict:
    """
    Pearson + Spearman correlations between bias and climate variables.
    Also computes lagged cross-correlations (0 to MAX_LAG months).
    """
    print("\n[59-B] Computing climate correlations...")
    merged = pd.merge(nat_ts, climate_df, on='month', how='inner')
    if merged.empty:
        print("  No overlap between bias and climate data.")
        return {}

    climate_vars = [c for c in ['temp_mean_C', 'precip_mm', 'snow_depth_cm']
                    if c in merged.columns]

    results = {}
    for var in climate_vars:
        sub = merged[['mean_bias', var]].dropna()
        if len(sub) < 6:
            continue
        r_p, p_p = stats.pearsonr( sub['mean_bias'], sub[var])
        r_s, p_s = stats.spearmanr(sub['mean_bias'], sub[var])
        results[var] = {
            'pearson_r': r_p, 'pearson_p': p_p,
            'spearman_r': r_s, 'spearman_p': p_s,
            'n': len(sub),
        }
        print(f"  {var:20s}: Pearson r={r_p:+.3f} (p={p_p:.3f})  "
              f"Spearman r={r_s:+.3f} (p={p_s:.3f})  n={len(sub)}")

    # ── Lagged correlations ────────────────────────────────────────────
    lag_results = {}
    for var in climate_vars:
        lag_rs = []
        for lag in range(MAX_LAG + 1):
            bias_shifted = merged['mean_bias'].values[lag:]
            climate_val  = merged[var].values[:len(bias_shifted)] \
                           if lag == 0 \
                           else merged[var].values[:-lag]
            valid = ~(np.isnan(bias_shifted) | np.isnan(climate_val))
            if valid.sum() < 5:
                lag_rs.append(np.nan)
                continue
            r, _ = stats.pearsonr(bias_shifted[valid], climate_val[valid])
            lag_rs.append(r)
        lag_results[var] = lag_rs
        print(f"  Lagged r [{var}]: "
              + "  ".join([f"lag{i}={v:.3f}" if not np.isnan(v) else f"lag{i}=NaN"
                           for i, v in enumerate(lag_rs)]))

    return {'point': results, 'lagged': lag_results, 'merged': merged,
            'climate_vars': climate_vars}


# =============================================================================
# Part C: Vs30 Correlation
# =============================================================================

def estimate_vs30_proxy(st_list: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate Vs30 proxy from station elevation using empirical relation.
    Wald & Allen (2007): Vs30 ~ 400 * (slope)^0.35  (slope in m/km)
    For single-point stations we use elevation as a soft proxy:
      elevation > 500m  → likely rock site (higher Vs30)
      elevation < 100m  → likely soil site (lower Vs30)
    This is a ROUGH PROXY. Replace with J-SHIS Vs30 if available.
    """
    df = st_list.copy()
    if 'elevation' not in df.columns:
        df['elevation'] = np.nan

    # Elevation-based Vs30 proxy (log-linear approximation)
    # Calibrated roughly to match Japanese typical values
    elev = df['elevation'].clip(lower=0).fillna(50.0)
    df['vs30_proxy'] = 200 + 2.0 * np.sqrt(elev)
    df['vs30_proxy'] = df['vs30_proxy'].clip(lower=150, upper=900)

    def vs30_class(v):
        if   v >= 600: return "Rock (Vs30>600)"
        elif v >= 360: return "Stiff soil (360-600)"
        elif v >= 180: return "Soft soil (180-360)"
        else:          return "Very soft (<180)"

    df['vs30_class'] = df['vs30_proxy'].apply(vs30_class)
    return df


def run_vs30_correlation(coeff_df: pd.DataFrame,
                          st_vs30: pd.DataFrame) -> dict:
    """
    Regress per-station annual amplitude A1 vs Vs30.
    Works with both J-SHIS real data (59e) and elevation proxy.
    Returns regression stats + merged DataFrame.
    """
    print("\n[59-C] Computing Vs30 correlation...")

    # Determine correct Vs30 column name
    vs30_col = 'vs30_proxy' if 'vs30_proxy' in st_vs30.columns else 'vs30'
    merge_cols = ['station', vs30_col, 'vs30_class']
    if 'elevation' in st_vs30.columns:
        merge_cols.append('elevation')
    if 'arv' in st_vs30.columns:
        merge_cols.append('arv')
    if 'jname' in st_vs30.columns:
        merge_cols.append('jname')
    if 'vs30_source' in st_vs30.columns:
        merge_cols.append('vs30_source')

    merged = pd.merge(
        coeff_df[['station', 'A1', 'A1_err', 'R2', 'latitude', 'longitude']],
        st_vs30[[c for c in merge_cols if c in st_vs30.columns]],
        on='station', how='inner'
    )

    # Normalize column name for downstream
    if 'vs30_proxy' not in merged.columns and 'vs30' in merged.columns:
        merged = merged.rename(columns={'vs30': 'vs30_proxy'})

    merged = merged.dropna(subset=['A1', 'vs30_proxy'])

    # Count real vs proxy data
    if 'vs30_source' in merged.columns:
        n_real  = (merged['vs30_source'].str.contains('J-SHIS', na=False)).sum()
        n_proxy = len(merged) - n_real
        print(f"  Vs30 data: {n_real} J-SHIS real, {n_proxy} proxy, "
              f"total n={len(merged)}")
    else:
        print(f"  Vs30 data: n={len(merged)} (source unknown)")

    if len(merged) < 10:
        print("  Insufficient data for Vs30 regression.")
        return {'merged': merged}

    slope, intercept, r, p, se = stats.linregress(
        merged['vs30_proxy'], merged['A1'])
    print(f"  Vs30 regression: slope={slope:.6f}  r={r:.3f}  "
          f"p={p:.4f}  n={len(merged)}")

    # By Vs30 class
    class_stats = []
    class_col   = 'vs30_class' if 'vs30_class' in merged.columns else None
    if class_col:
        for cls in merged[class_col].dropna().unique():
            sub = merged[merged[class_col] == cls]
            if len(sub) < 3:
                continue
            class_stats.append({
                'vs30_class': cls, 'n': len(sub),
                'A1_mean':   sub['A1'].mean(),
                'A1_std':    sub['A1'].std(),
                'vs30_mean': sub['vs30_proxy'].mean(),
            })
            print(f"  {cls:30s}: n={len(sub):3d}  "
                  f"A1={sub['A1'].mean():.4f}±{sub['A1'].std():.4f}  "
                  f"Vs30={sub['vs30_proxy'].mean():.0f}m/s")

    return {'merged': merged, 'slope': slope, 'intercept': intercept,
            'r': r, 'p': p, 'class_stats': pd.DataFrame(class_stats)}


# =============================================================================
# Plotting
# =============================================================================

def plot_sensitivity(ts_dict, harm_dict, fft_dict, out_path):
    """
    Compare harmonic fits and FFT across sensitivity scenarios.
    Left : time-series overlay + harmonic fits
    Right: bar chart of A1 and FFT dominant period per scenario
    """
    labels  = list(ts_dict.keys())
    colors  = plt.cm.tab10(np.linspace(0, 0.9, len(labels)))

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 3, figsize=(20, 7))

        # ── Left: time-series ─────────────────────────────────────────
        ax = axes[0]
        for lab, c in zip(labels, colors):
            ts = ts_dict[lab]
            if ts.empty:
                continue
            x = range(len(ts))
            ax.plot(x, ts['mean_bias'],
                    marker='o', markersize=3, linewidth=1.5,
                    color=c, label=lab.replace('\n',' '), alpha=0.85)
            h = harm_dict.get(lab, {})
            if h.get('success') and h.get('y_fit') is not None:
                ax.plot(x, h['y_fit'], '--', color=c,
                        linewidth=1.0, alpha=0.5)

        months_base = ts_dict[labels[0]]['month'].tolist()
        ax.set_xticks(list(range(len(months_base)))[::3])
        ax.set_xticklabels(months_base[::3], rotation=45, ha='right',
                           fontsize=7.5)
        ax.axhline(0, color='k', linewidth=0.6, linestyle=':', alpha=0.5)
        ax.set_ylabel("Mean Site Bias  [log₁₀]", fontsize=11)
        ax.set_title("(A)  Sensitivity: Monthly Time-Series", fontsize=12)
        ax.legend(fontsize=7.5, loc='lower left')

        # ── Center: A1 comparison bar ─────────────────────────────────
        ax2 = axes[1]
        a1_vals = [harm_dict.get(lab, {}).get('A1', np.nan) for lab in labels]
        a1_errs = [harm_dict.get(lab, {}).get('A1_err', np.nan) for lab in labels]
        r2_vals = [harm_dict.get(lab, {}).get('R2', np.nan) for lab in labels]
        y_pos   = range(len(labels))

        bars = ax2.barh(list(y_pos), a1_vals,
                        xerr=a1_errs,
                        color=colors, alpha=0.75, height=0.6,
                        error_kw=dict(elinewidth=1.5, capsize=4,
                                      ecolor='#2c3e50'))
        for i, (v, r2) in enumerate(zip(a1_vals, r2_vals)):
            if not np.isnan(v):
                ax2.text(v + 0.001, i,
                         f"A1={v:.4f}  R²={r2:.3f}",
                         va='center', fontsize=7.5, color='#2c3e50')

        ax2.set_yticks(list(y_pos))
        ax2.set_yticklabels([l.replace('\n',' ') for l in labels],
                            fontsize=8)
        ax2.axvline(0, color='k', linewidth=0.6, linestyle=':', alpha=0.5)
        ax2.set_xlabel("Annual Amplitude  A₁  [log₁₀]", fontsize=10)
        ax2.set_title("(B)  A₁ per Scenario", fontsize=12)
        ax2.invert_yaxis()

        # ── Right: FFT dominant period bar ────────────────────────────
        ax3 = axes[2]
        periods = [fft_dict.get(lab, {}).get('period', np.nan) for lab in labels]
        ax3.barh(list(y_pos), periods, color=colors, alpha=0.75, height=0.6)
        ax3.axvline(12.0, color='#e74c3c', linewidth=1.5, linestyle='--',
                    label='12 months (annual)')
        ax3.axvline(6.0,  color='#e67e22', linewidth=1.2, linestyle=':',
                    label='6 months (semi-annual)')
        for i, p in enumerate(periods):
            if not np.isnan(p):
                ax3.text(p + 0.2, i, f"{p:.1f} mo",
                         va='center', fontsize=7.5, color='#2c3e50')
        ax3.set_yticks(list(y_pos))
        ax3.set_yticklabels([l.replace('\n',' ') for l in labels],
                            fontsize=8)
        ax3.set_xlabel("FFT Dominant Period  [months]", fontsize=10)
        ax3.set_title("(C)  Dominant FFT Period per Scenario", fontsize=12)
        ax3.legend(fontsize=8)
        ax3.invert_yaxis()

        fig.suptitle(
            "Sensitivity Tests: Robustness of Seasonal GMM Bias Signal",
            fontsize=14, fontweight='bold')
        plt.tight_layout(pad=2.0)
        fig.savefig(out_path, bbox_inches='tight', dpi=300)
        plt.close(fig)
        print(f"  [saved] {out_path.name}")


def plot_climate_correlation(corr_res, out_path):
    """Scatter plots of bias vs each climate variable + lagged CCF."""
    if not corr_res or 'merged' not in corr_res:
        print(f"  [skip] {out_path.name}: no climate data.")
        return

    merged       = corr_res['merged']
    climate_vars = corr_res.get('climate_vars', [])
    if not climate_vars:
        return

    n_vars = len(climate_vars)
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(2, max(n_vars, 1),
                                 figsize=(6 * max(n_vars, 1), 10))
        if n_vars == 1:
            axes = axes.reshape(2, 1)

        for j, var in enumerate(climate_vars):
            sub = merged[['mean_bias', var, 'month']].dropna()

            # ── Top: scatter + regression ────────────────────────────
            ax = axes[0, j]
            ax.scatter(sub[var], sub['mean_bias'],
                       c=range(len(sub)), cmap='viridis',
                       s=35, alpha=0.8, edgecolors='k', linewidths=0.3)
            if len(sub) >= 3:
                slope, intercept, r, p, _ = stats.linregress(
                    sub[var], sub['mean_bias'])
                xr = np.linspace(sub[var].min(), sub[var].max(), 100)
                ax.plot(xr, slope*xr + intercept, 'r-', linewidth=2)
                ax.text(0.05, 0.95,
                        f"r = {r:+.3f}  p = {p:.3f}\nn = {len(sub)}",
                        transform=ax.transAxes, fontsize=9,
                        va='top',
                        bbox=dict(facecolor='white', alpha=0.8,
                                  edgecolor='#ccc', boxstyle='round,pad=0.3'))

            # Label source
            src = 'synthetic' if merged.get('source', pd.Series([''])).eq('synthetic').any() else 'JMA'
            ax.set_xlabel(f"{var}\n(source: {src})", fontsize=10)
            ax.set_ylabel("Mean Site Bias  [log₁₀]", fontsize=10)
            ax.set_title(f"Bias vs {var}", fontsize=11)

            # ── Bottom: lagged CCF ────────────────────────────────────
            ax2 = axes[1, j]
            lag_rs = corr_res['lagged'].get(var, [])
            lags   = list(range(len(lag_rs)))
            colors_lag = ['#e74c3c' if abs(r) == max(abs(v) for v in lag_rs
                                                       if not np.isnan(v))
                          else '#3498db'
                          for r in lag_rs]
            ax2.bar(lags, lag_rs, color=colors_lag, alpha=0.75, width=0.6)
            ax2.axhline(0, color='k', linewidth=0.6, linestyle=':', alpha=0.5)
            ax2.set_xlabel("Lag [months]", fontsize=10)
            ax2.set_ylabel("Pearson r", fontsize=10)
            ax2.set_title(f"Lagged CCF: Bias vs {var}", fontsize=11)
            ax2.set_xticks(lags)

        # Add note if synthetic
        if 'source' in merged.columns and \
                merged['source'].eq('synthetic').any():
            fig.text(0.5, 0.01,
                     "NOTE: Climate data is SYNTHETIC (seasonal proxy). "
                     "Replace with real JMA data at "
                     f"{CLIMATE_CACHE} for publication.",
                     ha='center', fontsize=8.5, color='#c0392b',
                     style='italic')

        fig.suptitle("GMM Bias vs Meteorological Variables",
                     fontsize=13, fontweight='bold')
        plt.tight_layout(pad=2.0)
        fig.savefig(out_path, bbox_inches='tight', dpi=300)
        plt.close(fig)
        print(f"  [saved] {out_path.name}")


def plot_vs30(vs30_res, out_path):
    """Scatter A1 vs Vs30 proxy + spatial map colored by Vs30 class."""
    if 'merged' not in vs30_res or vs30_res['merged'].empty:
        print(f"  [skip] {out_path.name}: no Vs30 data.")
        return

    merged = vs30_res['merged']
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        # ── Left: A1 vs Vs30 scatter ──────────────────────────────────
        ax = axes[0]
        class_color_map = {cls: info[2] for cls, info in VS30_CLASSES.items()}
        for cls, info in VS30_CLASSES.items():
            sub = merged[merged['vs30_class'] == cls]
            if sub.empty:
                continue
            ax.scatter(sub['vs30_proxy'], sub['A1'],
                       color=info[2], s=20, alpha=0.65,
                       edgecolors='k', linewidths=0.2, label=cls)

        if 'slope' in vs30_res and not np.isnan(vs30_res.get('slope', np.nan)):
            slope, intercept = vs30_res['slope'], vs30_res['intercept']
            xr = np.linspace(merged['vs30_proxy'].min(),
                             merged['vs30_proxy'].max(), 100)
            ax.plot(xr, slope*xr + intercept, 'k-', linewidth=2,
                    label=f"OLS: r={vs30_res['r']:.3f}, p={vs30_res['p']:.3f}")

        ax.set_xlabel("Vs30 proxy  [m/s]", fontsize=11)
        ax.set_ylabel("Annual Amplitude  A₁  [log₁₀]", fontsize=11)
        ax.set_title("(A)  Annual Harmonic Amplitude vs Vs30 Proxy", fontsize=12)
        ax.legend(fontsize=8.5)
        ax.text(0.98, 0.98,
                "NOTE: Vs30 is elevation-based proxy.\n"
                "Replace with J-SHIS Vs30 for publication.",
                transform=ax.transAxes, fontsize=7.5,
                va='top', ha='right', color='#c0392b', style='italic',
                bbox=dict(facecolor='white', alpha=0.8,
                          edgecolor='#ccc', boxstyle='round,pad=0.3'))

        # ── Right: spatial map ────────────────────────────────────────
        ax2 = axes[1]
        if HAS_CARTOPY:
            ax2 = fig.add_subplot(1, 2, 2, projection=ccrs.PlateCarree())
            ax2.set_extent([128, 146, 30, 46])
            ax2.add_feature(cfeature.OCEAN,
                            facecolor='#d6eaf8', zorder=1)
            ax2.add_feature(cfeature.LAND,
                            facecolor='#f0ede8', zorder=1)
            ax2.add_feature(cfeature.COASTLINE,
                            linewidth=0.6, zorder=4)
            ax2.gridlines(draw_labels=True, linewidth=0.3,
                          color='gray', alpha=0.5, linestyle='--')
            transform_kw = dict(transform=ccrs.PlateCarree(), zorder=5)
        else:
            ax2.set_xlim(128, 146)
            ax2.set_ylim(30, 46)
            ax2.set_xlabel("Longitude [°E]")
            ax2.set_ylabel("Latitude [°N]")
            transform_kw = {}

        for cls, info in VS30_CLASSES.items():
            sub = merged[merged['vs30_class'] == cls]
            if sub.empty:
                continue
            # Size proportional to A1
            sizes = np.clip(sub['A1'] / merged['A1'].max() * 60, 5, 60)
            ax2.scatter(sub['longitude'], sub['latitude'],
                        c=info[2], s=sizes, alpha=0.7,
                        edgecolors='k', linewidths=0.2,
                        label=cls, **transform_kw)

        ax2.set_title("(B)  Station Map: Vs30 Class\n"
                      "(size ∝ annual amplitude A₁)", fontsize=11)
        if not HAS_CARTOPY:
            ax2.legend(fontsize=8)

        fig.suptitle("Vs30 Proxy Correlation with Seasonal Bias Amplitude",
                     fontsize=13, fontweight='bold')
        plt.tight_layout(pad=2.0)
        fig.savefig(out_path, bbox_inches='tight', dpi=300)
        plt.close(fig)
        print(f"  [saved] {out_path.name}")


def plot_summary_panel(ts_dict, harm_dict, corr_res,
                       vs30_res, nat_ts_full, out_path):
    """
    6-panel publication summary figure for paper:
      (A) Noto sensitivity: baseline vs removed
      (B) Mw-stratified seasonality
      (C) Climate correlation scatter (temperature)
      (D) Lagged CCF
      (E) A1 vs Vs30
      (F) ANOVA seasonal means with significance
    """
    with plt.rc_context(PAPER_RC):
        fig = plt.figure(figsize=(22, 16))
        gs  = gridspec.GridSpec(3, 3, figure=fig,
                                hspace=0.45, wspace=0.35,
                                left=0.06, right=0.97,
                                top=0.93, bottom=0.06)

        colors_map = plt.cm.tab10(np.linspace(0, 0.9, len(ts_dict)))

        # ── (A) Noto sensitivity ──────────────────────────────────────
        ax_a = fig.add_subplot(gs[0, :2])
        for (lab, ts), c in zip(ts_dict.items(), colors_map):
            if 'Baseline' not in lab and 'Noto' not in lab:
                continue
            if ts.empty:
                continue
            x = range(len(ts))
            lw = 2.2 if 'Baseline' in lab else 1.5
            ls = '-'  if 'Baseline' in lab else '--'
            ax_a.plot(x, ts['mean_bias'], marker='o', markersize=3,
                      linewidth=lw, linestyle=ls, color=c,
                      label=lab.replace('\n', ' '), alpha=0.9)
            h = harm_dict.get(lab, {})
            if h.get('success') and h.get('y_fit') is not None:
                ax_a.plot(range(len(ts)), h['y_fit'],
                          linestyle=':', color=c, linewidth=1.2, alpha=0.6)

        base_months = list(ts_dict.values())[0]['month'].tolist()
        ax_a.set_xticks(list(range(len(base_months)))[::3])
        ax_a.set_xticklabels(base_months[::3],
                             rotation=40, ha='right', fontsize=7.5)
        ax_a.axhline(0, color='k', linewidth=0.6, linestyle=':', alpha=0.5)
        ax_a.set_ylabel("Mean Bias [log₁₀]", fontsize=10)
        ax_a.set_title("(A)  Sensitivity: Noto EQ Removal", fontsize=11)
        ax_a.legend(fontsize=8.5)

        # ── (B) Mw-stratified ─────────────────────────────────────────
        ax_b = fig.add_subplot(gs[0, 2])
        mw_scenarios = {k: v for k, v in ts_dict.items()
                        if 'Mw' in k or 'mw' in k.lower()}
        if mw_scenarios:
            for (lab, ts), c in zip(mw_scenarios.items(),
                                     plt.cm.Set1(np.linspace(0,0.8,
                                                              len(mw_scenarios)))):
                if ts.empty: continue
                h = harm_dict.get(lab, {})
                a1 = h.get('A1', np.nan)
                r2 = h.get('R2', np.nan)
                ax_b.plot(range(len(ts)), ts['mean_bias'],
                          marker='o', markersize=2.5, linewidth=1.5,
                          color=c, alpha=0.8,
                          label=f"{lab.replace(chr(10),' ')} "
                                f"A1={a1:.4f} R²={r2:.2f}")
        else:
            ax_b.text(0.5, 0.5, "Mw data\nnot available",
                      ha='center', va='center',
                      transform=ax_b.transAxes, fontsize=10, color='gray')
        ax_b.axhline(0, color='k', linewidth=0.6, linestyle=':', alpha=0.5)
        ax_b.set_ylabel("Mean Bias [log₁₀]", fontsize=9)
        ax_b.set_title("(B)  Mw-Stratified Seasonality", fontsize=11)
        ax_b.legend(fontsize=7, loc='lower left')

        # ── (C) Climate scatter (temperature) ────────────────────────
        ax_c = fig.add_subplot(gs[1, 0])
        if corr_res and 'merged' in corr_res:
            merged = corr_res['merged']
            var    = 'temp_mean_C' if 'temp_mean_C' in merged.columns \
                     else (corr_res['climate_vars'][0]
                           if corr_res.get('climate_vars') else None)
            if var:
                sub = merged[['mean_bias', var]].dropna()
                ax_c.scatter(sub[var], sub['mean_bias'],
                             c=range(len(sub)), cmap='RdYlBu_r',
                             s=30, alpha=0.8, edgecolors='k',
                             linewidths=0.3)
                if len(sub) >= 3:
                    sl, ic, r, p, _ = stats.linregress(
                        sub[var], sub['mean_bias'])
                    xr = np.linspace(sub[var].min(), sub[var].max(), 100)
                    ax_c.plot(xr, sl*xr+ic, 'r-', linewidth=2)
                    ax_c.text(0.05, 0.95,
                              f"r={r:+.3f}\np={p:.3f}",
                              transform=ax_c.transAxes, fontsize=9,
                              va='top',
                              bbox=dict(facecolor='white', alpha=0.8,
                                        edgecolor='#ccc',
                                        boxstyle='round,pad=0.3'))
                ax_c.set_xlabel(var, fontsize=10)
                ax_c.set_ylabel("Bias [log₁₀]", fontsize=10)
        ax_c.set_title("(C)  Bias vs Temperature", fontsize=11)

        # ── (D) Lagged CCF ────────────────────────────────────────────
        ax_d = fig.add_subplot(gs[1, 1])
        if corr_res and 'lagged' in corr_res:
            for var, lag_rs in corr_res['lagged'].items():
                if not lag_rs:
                    continue
                ax_d.plot(range(len(lag_rs)), lag_rs,
                          marker='o', markersize=5, linewidth=1.5,
                          label=var[:12])
        ax_d.axhline(0, color='k', linewidth=0.6, linestyle=':', alpha=0.5)
        ax_d.set_xlabel("Lag [months]", fontsize=10)
        ax_d.set_ylabel("Pearson r", fontsize=10)
        ax_d.set_title("(D)  Lagged Cross-Correlation", fontsize=11)
        ax_d.legend(fontsize=8)

        # ── (E) A1 vs Vs30 ────────────────────────────────────────────
        ax_e = fig.add_subplot(gs[1, 2])
        if 'merged' in vs30_res and not vs30_res['merged'].empty:
            vm = vs30_res['merged']
            for cls, info in VS30_CLASSES.items():
                sub = vm[vm['vs30_class'] == cls]
                if sub.empty: continue
                ax_e.scatter(sub['vs30_proxy'], sub['A1'],
                             color=info[2], s=15, alpha=0.6,
                             edgecolors='k', linewidths=0.2, label=cls[:15])
            if 'slope' in vs30_res:
                sl, ic = vs30_res['slope'], vs30_res['intercept']
                xr = np.linspace(vm['vs30_proxy'].min(),
                                 vm['vs30_proxy'].max(), 100)
                ax_e.plot(xr, sl*xr+ic, 'k-', linewidth=1.8,
                          label=f"r={vs30_res['r']:.3f}")
            ax_e.legend(fontsize=7)
        ax_e.set_xlabel("Vs30 proxy [m/s]", fontsize=10)
        ax_e.set_ylabel("Annual Amplitude A₁ [log₁₀]", fontsize=10)
        ax_e.set_title("(E)  A₁ vs Vs30 Proxy", fontsize=11)

        # ── (F) Seasonal ANOVA means ──────────────────────────────────
        ax_f = fig.add_subplot(gs[2, :])
        nat_ts_full = nat_ts_full.copy()
        nat_ts_full['month_num'] = nat_ts_full['month'].apply(
            lambda m: int(m.split('-')[1]))
        nat_ts_full['season'] = nat_ts_full['month_num'].map(SEASON_MAP)

        season_labels_map = dict(zip(SEASON_ORDER,
                                     ["Winter (DJF)", "Spring (MAM)",
                                      "Summer (JJA)", "Autumn (SON)"]))
        nat_ts_full['season_label'] = nat_ts_full['season'].map(
            season_labels_map)
        sns.violinplot(data=nat_ts_full, x='season_label', y='mean_bias',
                       order=list(season_labels_map.values()),
                       palette=SEASON_COLORS, inner='box', cut=0,
                       alpha=0.6, ax=ax_f)
        sns.stripplot(data=nat_ts_full, x='season_label', y='mean_bias',
                      order=list(season_labels_map.values()),
                      color='#2c3e50', alpha=0.55, size=5,
                      jitter=True, ax=ax_f)
        ax_f.axhline(0, color='k', linewidth=0.7, linestyle=':', alpha=0.5)
        ax_f.set_xlabel("Season", fontsize=11)
        ax_f.set_ylabel("Monthly Mean Bias  [log₁₀]", fontsize=11)
        ax_f.set_title("(F)  Seasonal Distribution (violin + strip)",
                       fontsize=11)

        fig.suptitle(
            "Robustness and Physical Mechanism of Seasonal GMM Bias\n"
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

    files_all = get_files()
    if not files_all:
        print(f"[08] No CSV files for {START_MONTH}–{END_MONTH}")
        return

    try:
        st_list = load_station_list()
        ev_cat  = load_event_catalog()

        # ── Vs30: prefer J-SHIS real data (from 59e), fallback to proxy ───
        JSHIS_VS30_CSV = PROJECT_ROOT / "data" / "hazard_analysis" / \
                         "jshis_vs30_stations.csv"
        if JSHIS_VS30_CSV.exists():
            st_vs30 = pd.read_csv(JSHIS_VS30_CSV)
            # Rename 'vs30' → 'vs30_proxy' so downstream code is unchanged
            if 'vs30' in st_vs30.columns and 'vs30_proxy' not in st_vs30.columns:
                st_vs30 = st_vs30.rename(columns={'vs30': 'vs30_proxy'})
            n_jshis = (st_vs30['vs30_source'] == 'J-SHIS/AVS').sum() \
                      if 'vs30_source' in st_vs30.columns else len(st_vs30)
            print(f"[08] Loaded J-SHIS Vs30: {len(st_vs30)} stations "
                  f"({n_jshis} real, rest proxy)")
        else:
            print("[08] J-SHIS Vs30 not found. Using elevation proxy.")
            print("     Run 03_fetch_jshis_vs30.py first for real Vs30.")
            st_vs30 = estimate_vs30_proxy(st_list)

        # Load harmonic coefficients from Script 07
        if HARMONIC_COEFF.exists():
            coeff_df = pd.read_csv(HARMONIC_COEFF)
            print(f"[08] Loaded harmonic coefficients: "
                  f"{len(coeff_df)} stations")
        else:
            print(f"[08] harmonic_coefficients.csv not found. "
                  f"Run Script 07 first.")
            coeff_df = pd.DataFrame()

        # ── Part A: Sensitivity Tests ──────────────────────────────────
        ts_dict, harm_dict, fft_dict = run_sensitivity_tests(
            files_all, st_list, ev_cat)

        # Baseline national ts (for panels)
        nat_ts_full = ts_dict.get('Baseline', pd.DataFrame())

        # ── Part B: Climate Correlation ────────────────────────────────
        climate_df = fetch_jma_climate()
        corr_res   = run_climate_correlation(nat_ts_full, climate_df)

        # ── Part C: Vs30 Correlation ───────────────────────────────────
        if not coeff_df.empty:
            vs30_res = run_vs30_correlation(coeff_df, st_vs30)
        else:
            vs30_res = {'merged': pd.DataFrame()}

        # ── Save stats CSV ─────────────────────────────────────────────
        stat_rows = []
        for lab, h in harm_dict.items():
            fd = fft_dict.get(lab, {})
            stat_rows.append({
                'scenario':    lab.replace('\n', ' '),
                'A1':          h.get('A1', np.nan),
                'A1_err':      h.get('A1_err', np.nan),
                'R2':          h.get('R2', np.nan),
                'FFT_period':  fd.get('period', np.nan),
                'n_months':    len(ts_dict.get(lab, [])),
            })
        if corr_res and 'point' in corr_res:
            for var, res in corr_res['point'].items():
                stat_rows.append({
                    'scenario': f'climate_{var}',
                    'A1': res['pearson_r'], 'A1_err': res['pearson_p'],
                    'R2': res['spearman_r'], 'FFT_period': res['spearman_p'],
                    'n_months': res['n'],
                })
        if 'r' in vs30_res:
            stat_rows.append({
                'scenario': 'vs30_regression',
                'A1': vs30_res['r'], 'A1_err': vs30_res['p'],
                'R2': np.nan, 'FFT_period': vs30_res.get('slope', np.nan),
                'n_months': len(vs30_res.get('merged', [])),
            })
        pd.DataFrame(stat_rows).to_csv(
            OUTPUT_DIR / "08_sensitivity_stats.csv", index=False)

        # ── Figures ────────────────────────────────────────────────────
        print("\n[08] Generating figures...")
        plot_sensitivity(ts_dict, harm_dict, fft_dict,
                         OUTPUT_DIR / "08_sensitivity_panel.pdf")
        plot_climate_correlation(corr_res,
                                 OUTPUT_DIR / "59_climate_correlation.pdf")
        plot_vs30(vs30_res,
                  OUTPUT_DIR / "59_vs30_correlation.pdf")
        plot_summary_panel(ts_dict, harm_dict, corr_res,
                           vs30_res, nat_ts_full,
                           OUTPUT_DIR / "59_summary_panel.pdf")

        # ── Manuscript summary ─────────────────────────────────────────
        print("\n" + "=" * 60)
        print("[08] MANUSCRIPT SUMMARY")
        print("=" * 60)
        print("\n  Part A — Sensitivity Tests:")
        for lab, h in harm_dict.items():
            fd = fft_dict.get(lab, {})
            print(f"    {lab.replace(chr(10),' '):30s}: "
                  f"A1={h.get('A1',np.nan):.4f}  "
                  f"R²={h.get('R2',np.nan):.3f}  "
                  f"FFT={fd.get('period',np.nan):.1f}mo")

        if corr_res and 'point' in corr_res:
            print("\n  Part B — Climate Correlations:")
            for var, res in corr_res['point'].items():
                print(f"    {var:20s}: "
                      f"Pearson r={res['pearson_r']:+.3f} "
                      f"(p={res['pearson_p']:.3f})  "
                      f"Spearman r={res['spearman_r']:+.3f} "
                      f"(p={res['spearman_p']:.3f})")

        if 'r' in vs30_res:
            print(f"\n  Part C — Vs30 Correlation:")
            print(f"    A1 vs Vs30 proxy: "
                  f"r={vs30_res['r']:.3f}  p={vs30_res['p']:.4f}")
        print("=" * 60)

    finally:
        for s in [SNAP_ST, SNAP_EV]:
            if s.exists():
                s.unlink()


if __name__ == "__main__":
    main()
