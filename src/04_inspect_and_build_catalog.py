# Copyright (c) 2026 Isao Kurosawa. Released under the MIT License (see LICENSE).
# SPDX-License-Identifier: MIT

"""
================================================================================
[2026-03-17] src/04_inspect_and_build_catalog.py

Purpose:
    Step 1: Inspect actual column structure of monthly CSVs
    Step 2: Attempt to build event_catalog.csv from available columns
    Step 3: Print actionable diagnosis for Script 06

Run this BEFORE re-running Script 06.
================================================================================
"""

import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_DIR      = PROJECT_ROOT / "data" / "hazard_analysis" / "monthly_results"
OUT_CATALOG  = PROJECT_ROOT / "data" / "hazard_analysis" / "event_catalog.csv"

START_MONTH = "2023-04"
END_MONTH   = "2025-10"

def main():
    files = sorted([f for f in CSV_DIR.glob("20*.csv")
                    if START_MONTH <= f.stem <= END_MONTH])
    if not files:
        print(f"No CSV files found in {CSV_DIR}")
        return

    # ── Step 1: Inspect first file ─────────────────────────────────────────
    print("=" * 60)
    print("STEP 1: Column inspection (first monthly CSV)")
    print("=" * 60)
    sample = pd.read_csv(files[0], nrows=5)
    print(f"\nFile : {files[0].name}")
    print(f"Shape: {pd.read_csv(files[0]).shape}")
    print(f"\nColumns ({len(sample.columns)}):")
    for col in sample.columns:
        dtype = sample[col].dtype
        vals  = sample[col].tolist()
        print(f"  {col:30s}  dtype={str(dtype):10s}  sample={vals}")

    # ── Step 2: Check all files for consistency ────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 2: Column consistency across all files")
    print("=" * 60)
    col_sets = {}
    for f in files[:5]:  # check first 5
        cols = tuple(pd.read_csv(f, nrows=0).columns.tolist())
        col_sets[f.name] = cols
    for fname, cols in col_sets.items():
        print(f"  {fname}: {cols}")

    all_cols = set(pd.read_csv(files[0], nrows=0).columns.tolist())

    # ── Step 3: Identify available metadata ───────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 3: Metadata availability diagnosis")
    print("=" * 60)

    # Possible column name variations
    LAT_COLS   = ['event_lat','ev_lat','hypo_lat','origin_lat',
                  'latitude_event','elat','source_lat']
    LON_COLS   = ['event_lon','ev_lon','hypo_lon','origin_lon',
                  'longitude_event','elon','source_lon']
    DEPTH_COLS = ['depth','depth_km','dep','focal_depth',
                  'hypo_depth','source_depth']
    MW_COLS    = ['mw','magnitude','mag','moment_magnitude',
                  'magnitude_mw','m_w']

    found_lat   = next((c for c in LAT_COLS   if c in all_cols), None)
    found_lon   = next((c for c in LON_COLS   if c in all_cols), None)
    found_depth = next((c for c in DEPTH_COLS if c in all_cols), None)
    found_mw    = next((c for c in MW_COLS    if c in all_cols), None)
    has_eventid = 'event_id' in all_cols

    print(f"  event_id  : {'FOUND' if has_eventid else 'NOT FOUND'}")
    print(f"  event lat : {found_lat  or 'NOT FOUND'}")
    print(f"  event lon : {found_lon  or 'NOT FOUND'}")
    print(f"  depth     : {found_depth or 'NOT FOUND'}")
    print(f"  magnitude : {found_mw   or 'NOT FOUND'}")

    # ── Step 4: Build event catalog if possible ────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 4: Building event catalog")
    print("=" * 60)

    needed = [c for c in [found_lat, found_lon, found_depth, found_mw]
              if c is not None]

    if not has_eventid:
        print("  CANNOT build catalog: 'event_id' column missing.")
        print("\n  ACTION REQUIRED:")
        print("  Your monthly CSVs do not contain event metadata.")
        print("  Please provide event_catalog.csv with columns:")
        print("  event_id, latitude, longitude, depth_km, mw")
        print("\n  Possible sources:")
        print("  - Hi-net/F-net JMA catalog")
        print("  - NIED unified hypocenter catalog")
        print("  - Script output from your GMM calculation pipeline")
        _print_catalog_template()
        return

    if not needed:
        print("  event_id found but NO metadata columns (lat/lon/depth/mw).")
        print("\n  ACTION REQUIRED:")
        print("  Please provide event_catalog.csv separately.")
        _print_catalog_template()
        return

    # Build catalog from monthly CSVs
    print(f"  Building from columns: {['event_id'] + needed}")
    print(f"  Processing {len(files)} files...")

    catalog_chunks = []
    for f in files:
        df = pd.read_csv(f, usecols=['event_id'] + needed)
        catalog_chunks.append(
            df.drop_duplicates('event_id')
        )
        print(f"  {f.name}: {df['event_id'].nunique()} unique events")

    catalog = (pd.concat(catalog_chunks, ignore_index=True)
                 .drop_duplicates('event_id')
                 .reset_index(drop=True))

    # Rename to standard names
    rename = {}
    if found_lat   and found_lat   != 'ev_lat':
        rename[found_lat]   = 'ev_lat'
    if found_lon   and found_lon   != 'ev_lon':
        rename[found_lon]   = 'ev_lon'
    if found_depth and found_depth != 'depth_km':
        rename[found_depth] = 'depth_km'
    if found_mw    and found_mw    != 'mw':
        rename[found_mw]    = 'mw'
    catalog.rename(columns=rename, inplace=True)
    # Also add latitude/longitude aliases for merger
    if 'ev_lat' in catalog.columns:
        catalog['latitude']  = catalog['ev_lat']
        catalog['longitude'] = catalog['ev_lon']

    catalog.to_csv(OUT_CATALOG, index=False)
    print(f"\n  Event catalog saved: {OUT_CATALOG}")
    print(f"  Total unique events : {len(catalog):,}")
    print(f"  Columns             : {catalog.columns.tolist()}")
    print(f"\n  Sample:\n{catalog.head(3).to_string()}")

    # ── Step 5: Summary stats for catalog ─────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 5: Catalog summary statistics")
    print("=" * 60)
    if 'mw' in catalog.columns:
        print(f"  Mw range : {catalog['mw'].min():.1f} – {catalog['mw'].max():.1f}")
        print(f"  Mw mean  : {catalog['mw'].mean():.2f}")
        bins = pd.cut(catalog['mw'], bins=[0,5,6,7,np.inf],
                      labels=['<5','5-6','6-7','≥7'], right=False)
        print(f"  Mw distribution:\n{bins.value_counts().sort_index()}")
    if 'depth_km' in catalog.columns:
        print(f"\n  Depth range : {catalog['depth_km'].min():.1f} – "
              f"{catalog['depth_km'].max():.1f} km")
        bins_d = pd.cut(catalog['depth_km'],
                        bins=[0,30,60,np.inf],
                        labels=['<30km','30-60km','≥60km'], right=False)
        print(f"  Depth distribution:\n{bins_d.value_counts().sort_index()}")

    print("\n  Re-run Script 06 — event catalog is now ready.")


def _print_catalog_template():
    """Print a template for manual event catalog creation."""
    print("\n  Template (event_catalog.csv):")
    print("  ┌──────────────┬──────────┬───────────┬──────────┬─────┐")
    print("  │ event_id     │ latitude │ longitude │ depth_km │ mw  │")
    print("  ├──────────────┼──────────┼───────────┼──────────┼─────┤")
    print("  │ 20230401001  │ 37.52    │ 137.21    │ 12.0     │ 4.2 │")
    print("  │ 20230402001  │ 35.81    │ 140.35    │ 45.0     │ 3.8 │")
    print("  └──────────────┴──────────┴───────────┴──────────┴─────┘")
    print("\n  Place file at:")
    print("  data/hazard_analysis/event_catalog.csv")


if __name__ == "__main__":
    main()
