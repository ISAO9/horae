# Copyright (c) 2026 Isao Kurosawa. Released under the MIT License (see LICENSE).
# SPDX-License-Identifier: MIT

"""
================================================================================
[2026-03-17] src/01_fetch_usgs_event_catalog.py

Purpose:
    Automatically build event_catalog.csv by fetching hypocenter metadata
    (latitude, longitude, depth_km, mw) from the USGS ComCat API.

    Strategy (bulk, not per-event):
      1. Collect all unique event_ids and their 'time' from monthly CSVs
      2. Group events by month → batch query USGS ComCat API (1 req/month)
         Endpoint: https://earthquake.usgs.gov/fdsnws/event/1/query
         Format  : CSV  (lightweight, no JSON parsing needed)
      3. Match returned events to our event_ids by exact ID match
      4. Save merged catalog to data/hazard_analysis/event_catalog.csv

    Why bulk instead of per-event:
      - 1,869 individual API calls ≈ 30+ minutes + rate limit risk
      - 31 monthly bulk calls ≈ 1–2 minutes
      - USGS ComCat CSV returns event_id as first column → exact match

    USGS ComCat API documentation:
      https://earthquake.usgs.gov/fdsnws/event/1/

    Rate limiting:
      USGS requests ≤ 1 req/sec for automated queries.
      This script sleeps 1.2s between requests to be polite.

    Output:
      data/hazard_analysis/event_catalog.csv
      Columns: event_id, ev_lat, ev_lon, depth_km, mw,
               time_utc, place, mag_type
================================================================================
"""

import time
import requests
import pandas as pd
import numpy as np
from io import StringIO
from pathlib import Path

# =============================================================================
# Path configuration
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_DIR      = PROJECT_ROOT / "data" / "hazard_analysis" / "monthly_results"
OUT_CATALOG  = PROJECT_ROOT / "data" / "hazard_analysis" / "event_catalog.csv"

START_MONTH  = "2023-04"
END_MONTH    = "2025-10"

# Japan bounding box (generous margin)
LAT_MIN, LAT_MAX = 24.0, 48.0
LON_MIN, LON_MAX = 120.0, 150.0

# USGS ComCat API base URL
COMCAT_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"

# Minimum Mw to fetch (set low to capture all events in our dataset)
MIN_MW = 2.5

# Sleep between API calls [seconds]
API_SLEEP = 1.2

# Retry settings
MAX_RETRIES = 3
RETRY_SLEEP = 5.0

# =============================================================================
# Step 1: Collect unique event_ids from monthly CSVs
# =============================================================================

def collect_event_ids() -> pd.DataFrame:
    """
    Read all monthly CSVs and collect unique (event_id, time) pairs.
    Uses the 'time' column to determine each event's date for batch queries.
    Returns DataFrame: [event_id, time_str, year_month]
    """
    files = sorted([f for f in CSV_DIR.glob("20*.csv")
                    if START_MONTH <= f.stem <= END_MONTH])
    if not files:
        raise FileNotFoundError(f"No monthly CSVs in {CSV_DIR}")

    print(f"[01] Scanning {len(files)} monthly files for event IDs...")
    chunks = []
    for f in files:
        df = pd.read_csv(f, usecols=['event_id', 'time'])
        df['year_month'] = f.stem
        chunks.append(df.drop_duplicates('event_id'))

    all_events = (pd.concat(chunks, ignore_index=True)
                    .drop_duplicates('event_id')
                    .reset_index(drop=True))

    # Parse time to datetime
    all_events['time_dt'] = pd.to_datetime(
        all_events['time'], errors='coerce', utc=True)

    print(f"[01] Unique events found: {len(all_events):,}")
    print(f"[01] Date range : {all_events['time_dt'].min()} "
          f"→ {all_events['time_dt'].max()}")
    return all_events


# =============================================================================
# Step 2: Bulk-fetch from USGS ComCat API (month-by-month)
# =============================================================================

def fetch_month(year: int, month: int,
                session: requests.Session) -> pd.DataFrame | None:
    """
    Fetch all earthquakes in Japan for the given calendar month
    from the USGS ComCat API.

    Returns DataFrame with columns:
      [id, time, latitude, longitude, depth, mag, magType, place, ...]
    or None on failure.
    """
    import calendar
    last_day = calendar.monthrange(year, month)[1]
    start    = f"{year:04d}-{month:02d}-01T00:00:00"
    end      = f"{year:04d}-{month:02d}-{last_day:02d}T23:59:59"

    params = {
        "format":       "csv",
        "starttime":    start,
        "endtime":      end,
        "minlatitude":  LAT_MIN,
        "maxlatitude":  LAT_MAX,
        "minlongitude": LON_MIN,
        "maxlongitude": LON_MAX,
        "minmagnitude": MIN_MW,
        "orderby":      "time",
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = session.get(COMCAT_URL, params=params, timeout=30)
            if resp.status_code == 200:
                text = resp.text.strip()
                if not text or text.startswith("Error"):
                    print(f"  [{year}-{month:02d}] API returned error: "
                          f"{text[:100]}")
                    return None
                df = pd.read_csv(StringIO(text))
                return df
            elif resp.status_code == 204:
                # No content = no events
                return pd.DataFrame()
            else:
                print(f"  [{year}-{month:02d}] HTTP {resp.status_code} "
                      f"(attempt {attempt}/{MAX_RETRIES})")
        except requests.exceptions.RequestException as e:
            print(f"  [{year}-{month:02d}] Request error: {e} "
                  f"(attempt {attempt}/{MAX_RETRIES})")
        if attempt < MAX_RETRIES:
            time.sleep(RETRY_SLEEP)

    return None


def fetch_all_months(year_months: list) -> pd.DataFrame:
    """
    Fetch USGS ComCat data for all year/month combinations.
    year_months: list of (year, month) tuples
    Returns concatenated DataFrame of all fetched events.
    """
    session = requests.Session()
    session.headers.update({'User-Agent': 'soc-seismic-research/1.0'})

    all_chunks = []
    total = len(year_months)

    print(f"\n[01] Fetching USGS ComCat data for {total} months...")
    print(f"      Japan bbox: [{LAT_MIN},{LAT_MAX}]N x [{LON_MIN},{LON_MAX}]E")
    print(f"      Min Mw    : {MIN_MW}")
    print()

    for i, (year, month) in enumerate(year_months):
        tag = f"{year:04d}-{month:02d}"
        print(f"  [{i+1:02d}/{total}] Fetching {tag} ... ", end='', flush=True)
        df = fetch_month(year, month, session)

        if df is None:
            print("FAILED (will retry or skip)")
        elif df.empty:
            print("0 events (no data in this period)")
        else:
            all_chunks.append(df)
            print(f"{len(df):,} events")

        # Polite delay
        if i < total - 1:
            time.sleep(API_SLEEP)

    if not all_chunks:
        raise RuntimeError("[01] No data fetched from USGS ComCat. "
                           "Check internet connection and API status.")

    full = (pd.concat(all_chunks, ignore_index=True)
              .drop_duplicates(subset=['id'])
              .reset_index(drop=True))
    print(f"\n[01] Total USGS events fetched: {len(full):,}")
    return full


# =============================================================================
# Step 3: Match USGS events to our event_ids
# =============================================================================

def normalize_comcat_id(raw_id: str) -> str:
    """
    USGS ComCat IDs in CSV may include network prefix (e.g. 'us6000k1bu').
    Our event_ids are already in this format, so just lowercase+strip.
    """
    return str(raw_id).strip().lower()


def match_and_build_catalog(our_events: pd.DataFrame,
                             usgs_df: pd.DataFrame) -> pd.DataFrame:
    """
    Match USGS-fetched events to our event_id list by exact ID.
    Returns catalog DataFrame with standardized column names.
    """
    # Normalize IDs for matching
    usgs_df['event_id_norm'] = usgs_df['id'].apply(normalize_comcat_id)
    our_events['event_id_norm'] = our_events['event_id'].apply(
        normalize_comcat_id)

    print(f"\n[01] Matching {len(our_events):,} our events to "
          f"{len(usgs_df):,} USGS events...")

    # Rename USGS columns to our standard
    col_map = {
        'id':        'event_id_usgs',
        'latitude':  'ev_lat',
        'longitude': 'ev_lon',
        'depth':     'depth_km',
        'mag':       'mw',
        'magType':   'mag_type',
        'time':      'time_utc',
        'place':     'place',
    }
    usgs_renamed = usgs_df.rename(columns={
        k: v for k, v in col_map.items() if k in usgs_df.columns})

    keep_cols = ['event_id_norm'] + [
        v for v in col_map.values() if v in usgs_renamed.columns]
    usgs_sub = usgs_renamed[keep_cols].copy()

    # Merge on normalized event_id
    merged = pd.merge(
        our_events[['event_id', 'event_id_norm']],
        usgs_sub,
        on='event_id_norm',
        how='left'
    )

    n_matched = merged['ev_lat'].notna().sum()
    n_total   = len(merged)
    print(f"[01] Matched: {n_matched:,} / {n_total:,} events "
          f"({n_matched/n_total*100:.1f}%)")

    # Events not matched (may be from outside Japan bbox or below min_mw)
    not_matched = merged[merged['ev_lat'].isna()]['event_id'].tolist()
    if not_matched:
        print(f"[01] Unmatched event_ids (first 10): "
              f"{not_matched[:10]}")
        print(f"      Possible causes:")
        print(f"      - Event outside bbox [{LAT_MIN},{LAT_MAX}N "
              f"{LON_MIN},{LON_MAX}E]")
        print(f"      - Event Mw < {MIN_MW}")
        print(f"      - event_id format mismatch")

    # Clean up output
    catalog = merged.drop(columns=['event_id_norm', 'event_id_usgs'],
                          errors='ignore').copy()

    # Type conversions
    for col in ['ev_lat', 'ev_lon', 'depth_km', 'mw']:
        if col in catalog.columns:
            catalog[col] = pd.to_numeric(catalog[col], errors='coerce')

    return catalog


# =============================================================================
# Step 4: Save and summarize
# =============================================================================

def save_and_summarize(catalog: pd.DataFrame):
    """Save catalog CSV and print summary statistics."""
    OUT_CATALOG.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(OUT_CATALOG, index=False)
    print(f"\n[01] Event catalog saved → {OUT_CATALOG}")
    print(f"      Shape   : {catalog.shape}")
    print(f"      Columns : {catalog.columns.tolist()}")

    matched = catalog.dropna(subset=['ev_lat'])
    print(f"\n[01] ===== Catalog Summary =====")
    print(f"  Total events    : {len(catalog):,}")
    print(f"  With metadata   : {len(matched):,} "
          f"({len(matched)/len(catalog)*100:.1f}%)")

    if 'mw' in matched.columns and matched['mw'].notna().any():
        print(f"\n  Magnitude distribution:")
        bins = pd.cut(matched['mw'],
                      bins=[0, 5, 6, 7, np.inf],
                      labels=['Mw < 5', '5-6', '6-7', 'Mw ≥ 7'],
                      right=False)
        for label, count in bins.value_counts().sort_index().items():
            print(f"    {label:10s}: {count:,}")
        print(f"  Mw range: {matched['mw'].min():.1f} – "
              f"{matched['mw'].max():.1f}")
        print(f"  Mw mean : {matched['mw'].mean():.2f} ± "
              f"{matched['mw'].std():.2f}")

    if 'depth_km' in matched.columns and matched['depth_km'].notna().any():
        print(f"\n  Depth distribution:")
        bins_d = pd.cut(matched['depth_km'],
                        bins=[0, 30, 60, np.inf],
                        labels=['< 30 km', '30–60 km', '≥ 60 km'],
                        right=False)
        for label, count in bins_d.value_counts().sort_index().items():
            print(f"    {label:10s}: {count:,}")
        print(f"  Depth range: {matched['depth_km'].min():.1f} – "
              f"{matched['depth_km'].max():.1f} km")

    if 'ev_lat' in matched.columns:
        print(f"\n  Spatial coverage:")
        print(f"  Lat: {matched['ev_lat'].min():.2f} – "
              f"{matched['ev_lat'].max():.2f}°N")
        print(f"  Lon: {matched['ev_lon'].min():.2f} – "
              f"{matched['ev_lon'].max():.2f}°E")

    print(f"\n  Next step: re-run Script 06 (06_bias_decomposition.py)")
    print(f"  The catalog will be auto-loaded from:")
    print(f"  {OUT_CATALOG}")


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 60)
    print("[01] USGS ComCat Event Catalog Fetcher")
    print("=" * 60)

    # Step 1: Collect event IDs from monthly CSVs
    our_events = collect_event_ids()

    # Step 2: Determine which months to query
    our_events['year']  = our_events['time_dt'].dt.year
    our_events['month'] = our_events['time_dt'].dt.month
    year_months = sorted(
        our_events[['year', 'month']].drop_duplicates()
        .itertuples(index=False, name=None)
    )
    # Also include months from file stem in case time parsing fails
    for ym_str in [f.stem for f in sorted(CSV_DIR.glob("20*.csv"))
                   if START_MONTH <= f.stem <= END_MONTH]:
        y, m = int(ym_str[:4]), int(ym_str[5:7])
        if (y, m) not in year_months:
            year_months.append((y, m))
    year_months = sorted(set(year_months))

    print(f"\n[01] Months to query: {len(year_months)}")
    for ym in year_months:
        print(f"  {ym[0]:04d}-{ym[1]:02d}", end="  ")
    print()

    # Step 3: Fetch from USGS ComCat
    usgs_df = fetch_all_months(year_months)

    # Step 4: Match and build catalog
    catalog = match_and_build_catalog(our_events, usgs_df)

    # Step 5: Save
    save_and_summarize(catalog)


if __name__ == "__main__":
    main()
