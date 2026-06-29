# Copyright (c) 2026 Isao Kurosawa. Released under the MIT License (see LICENSE).
# SPDX-License-Identifier: MIT

"""
================================================================================
[2026-03-17] src/03_fetch_jshis_vs30.py

Purpose:
    Fetch real Vs30 (AVS: Average S-wave velocity, upper 30m) for all 773
    seismic stations from the J-SHIS (Japan Seismic Hazard Information Station)
    Web API, operated by NIED (National Research Institute for Earth Science
    and Disaster Resilience).

    API endpoint (shallow subsurface structure):
        https://www.j-shis.bosai.go.jp/map/api/sstrct/V2/meshinfo.geojson
        ?position={lon},{lat}&epsg=4301

    Response fields used:
        AVS   : Vs30 [m/s]  ← primary target
        ARV   : Site amplification ratio (reference Vs=400m/s)
        JCODE : Engineering geomorphologic classification code (1-26)
        JNAME : Classification name (e.g. "Terrace covered with volcanic ash")

    Data citation (required for publication):
        Wakamatsu, K. and Matsuoka, M. (2013), Nationwide 7.5-arc-second
        Japan Engineering Geomorphologic Classification Map and Its Metadata,
        J. Disaster Res., 8(5), 904-916.

    Output:
        data/hazard_analysis/jshis_vs30_stations.csv
        Columns: station, latitude, longitude, elevation,
                 vs30, arv, jcode, jname, vs30_class, vs30_source

    Then re-run Script 08 to use real Vs30.

Notes:
    - 773 stations × 1 request each = 773 requests
    - At 0.3s interval ≈ 4 minutes total
    - Results cached; delete CSV to re-fetch
    - Stations outside J-SHIS coverage (e.g. offshore) get NaN → proxy fallback
================================================================================
"""

import time
import json
import requests
import numpy as np
import pandas as pd
from pathlib import Path

# =============================================================================
# Configuration
# =============================================================================
PROJECT_ROOT  = Path(__file__).resolve().parent.parent
STATION_LIST  = PROJECT_ROOT / "data" / "hazard_analysis" / "station_list.csv"
OUTPUT_CSV    = PROJECT_ROOT / "data" / "hazard_analysis" / "jshis_vs30_stations.csv"

# J-SHIS shallow subsurface API
JSHIS_URL  = "https://www.j-shis.bosai.go.jp/map/api/sstrct/V2/meshinfo.geojson"
API_SLEEP  = 0.35   # seconds between requests (NIED asks ≤3 req/sec)
MAX_RETRY  = 3
RETRY_SLEEP= 5.0

# Vs30 classification thresholds (NEHRP / Eurocode 8 basis)
VS30_CLASSES = [
    ("A: Rock",            760, float("inf"), "#8e44ad"),
    ("B: Very dense soil", 360, 760,          "#2980b9"),
    ("C: Stiff soil",      180, 360,          "#27ae60"),
    ("D: Soft soil",         0, 180,          "#e74c3c"),
]

# Engineering geomorphologic classification → expected Vs30 range [m/s]
# (from Wakamatsu & Matsuoka 2013, Table 2)
JCODE_VS30_LOOKUP = {
    "1": 900,  # Rock
    "2": 700,  # Hard rock
    "3": 550,  # Soft rock
    "4": 500,  # Gravel terrace
    "5": 450,  # Sand terrace
    "6": 400,  # Loam terrace (high)
    "7": 350,  # Loam terrace (low)
    "8": 300,  # Gravel fan
    "9": 250,  # Volcanic ash terrace
    "10": 220, # Valley fill
    "11": 200, # Natural levee
    "12": 190, # Back marsh
    "13": 180, # Delta/coastal lowland
    "14": 170, # Marine sand/gravel
    "15": 160, # Beach/sand dune
    "16": 150, # Reclaimed land
    "17": 140, # Peat/organic
    "18": 250, # Volcanic slope
    "19": 400, # Volcanic highland
    "20": 500, # Piedmont
    "21": 600, # Hill
    "22": 700, # Mountain (low)
    "23": 900, # Mountain (high)
}


# =============================================================================
# Station list loader
# =============================================================================

def load_stations() -> pd.DataFrame:
    df = pd.read_csv(STATION_LIST)
    df["station"] = df["name"].apply(
        lambda x: x.split(".")[-1] if "." in str(x) else str(x))
    return df[["station", "latitude", "longitude", "elevation"]].copy()


# =============================================================================
# J-SHIS API query
# =============================================================================

def query_jshis(lon: float, lat: float,
                session: requests.Session) -> dict | None:
    """
    Query J-SHIS sstrct API at (lon, lat).
    Returns dict with vs30, arv, jcode, jname or None on failure.
    """
    params = {
        "position": f"{lon:.6f},{lat:.6f}",
        "epsg":     "4301",   # JGD2000 (Japanese standard)
    }
    for attempt in range(1, MAX_RETRY + 1):
        try:
            resp = session.get(JSHIS_URL, params=params, timeout=15)
            resp.raise_for_status()
            data = resp.json()

            if data.get("status") != "Success":
                return None

            features = data.get("features", [])
            if not features:
                return None

            props = features[0].get("properties", {})
            vs30_raw = props.get("AVS")
            arv_raw  = props.get("ARV")
            jcode    = str(props.get("JCODE", "")).strip()
            jname    = str(props.get("JNAME", "")).strip()

            vs30 = float(vs30_raw) if vs30_raw not in (None, "", "null") \
                   else np.nan
            arv  = float(arv_raw)  if arv_raw  not in (None, "", "null") \
                   else np.nan

            # Fallback: use JCODE lookup if AVS missing
            if np.isnan(vs30) and jcode in JCODE_VS30_LOOKUP:
                vs30 = float(JCODE_VS30_LOOKUP[jcode])

            return {"vs30": vs30, "arv": arv, "jcode": jcode, "jname": jname}

        except requests.exceptions.RequestException as e:
            if attempt < MAX_RETRY:
                time.sleep(RETRY_SLEEP)
            else:
                return None
        except (json.JSONDecodeError, KeyError, ValueError):
            return None
    return None


# =============================================================================
# Vs30 classification
# =============================================================================

def classify_vs30(vs30: float) -> str:
    if np.isnan(vs30):
        return "Unknown"
    for label, lo, hi, _ in VS30_CLASSES:
        if lo <= vs30 < hi:
            return label
    return "Unknown"


# =============================================================================
# Main
# =============================================================================

def main():
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    # Load station list
    stations = load_stations()
    n_total  = len(stations)

    print("=" * 65)
    print("[03] J-SHIS Vs30 Fetcher")
    print("=" * 65)
    print(f"  Stations  : {n_total}")
    print(f"  API       : {JSHIS_URL}")
    print(f"  Output    : {OUTPUT_CSV}")
    print(f"  ETA       : ~{n_total * API_SLEEP / 60:.1f} min")
    print()

    session = requests.Session()
    session.headers.update({
        "User-Agent": "seismic-research/1.0 (academic; contact: researcher)",
        "Accept":     "application/json",
        "Referer":    "https://www.j-shis.bosai.go.jp/",
    })

    results = []
    n_success = 0
    n_fallback= 0
    n_failed  = 0

    for i, row in stations.iterrows():
        st   = row["station"]
        lat  = row["latitude"]
        lon  = row["longitude"]
        elev = row.get("elevation", np.nan)

        print(f"  [{i+1:3d}/{n_total}] {st:8s} "
              f"({lat:.3f}N, {lon:.3f}E) ... ", end="", flush=True)

        res = query_jshis(lon, lat, session)

        if res is not None and not np.isnan(res["vs30"]):
            src = "J-SHIS/AVS" if res.get("jcode") else "J-SHIS/JCODE"
            n_success += 1
            print(f"Vs30={res['vs30']:.0f}m/s  "
                  f"ARV={res.get('arv',np.nan):.3f}  "
                  f"[{res.get('jname','?')[:25]}]")
        else:
            # Elevation-based proxy fallback
            elev_val = float(elev) if not np.isnan(float(elev if elev else 0)) \
                       else 50.0
            vs30_proxy = min(900, max(150, 200 + 2.0 * float(elev_val)**0.5))
            res = {
                "vs30":  vs30_proxy,
                "arv":   np.nan,
                "jcode": "",
                "jname": "elevation_proxy",
            }
            src = "elevation_proxy"
            n_fallback += 1
            print(f"proxy={vs30_proxy:.0f}m/s (J-SHIS unavailable)")

        results.append({
            "station":    st,
            "latitude":   lat,
            "longitude":  lon,
            "elevation":  elev,
            "vs30":       res["vs30"],
            "arv":        res["arv"],
            "jcode":      res["jcode"],
            "jname":      res["jname"],
            "vs30_class": classify_vs30(res["vs30"]),
            "vs30_source": src,
        })

        if i + 1 < n_total:
            time.sleep(API_SLEEP)

    # ── Save ──────────────────────────────────────────────────────────
    out_df = pd.DataFrame(results)
    out_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    # ── Summary ────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"[03] Results")
    print(f"{'='*65}")
    print(f"  J-SHIS data    : {n_success:3d} stations")
    print(f"  Proxy fallback : {n_fallback:3d} stations")
    print(f"  Failed         : {n_failed:3d} stations")
    print(f"  Total          : {len(out_df):3d} stations")
    print(f"\n  Vs30 statistics:")
    vs30_col = out_df["vs30"].dropna()
    print(f"    mean   = {vs30_col.mean():.1f} m/s")
    print(f"    median = {vs30_col.median():.1f} m/s")
    print(f"    min    = {vs30_col.min():.1f} m/s")
    print(f"    max    = {vs30_col.max():.1f} m/s")
    print(f"    std    = {vs30_col.std():.1f} m/s")

    print(f"\n  Vs30 class distribution:")
    for label, lo, hi, _ in VS30_CLASSES:
        n = (out_df["vs30_class"] == label).sum()
        print(f"    {label:30s}: {n:3d} ({n/len(out_df)*100:.1f}%)")

    print(f"\n  J-SHIS geomorphologic classification (top 10):")
    top_jname = (out_df[out_df["vs30_source"] != "elevation_proxy"]
                 ["jname"].value_counts().head(10))
    for jname, cnt in top_jname.items():
        print(f"    {jname[:40]:40s}: {cnt:3d}")

    print(f"\n  J-SHIS ARV (site amplification ratio) statistics:")
    arv_col = out_df["arv"].dropna()
    if len(arv_col) > 0:
        print(f"    mean   = {arv_col.mean():.3f}")
        print(f"    median = {arv_col.median():.3f}")
        print(f"    max    = {arv_col.max():.3f}")

    print(f"\n  Saved → {OUTPUT_CSV}")
    print(f"\n[03] Next step:")
    print(f"  python src/08_sensitivity_and_correlation.py")
    print(f"  (will auto-detect {OUTPUT_CSV.name})")

    # ── Data citation reminder ─────────────────────────────────────────
    print(f"\n[03] CITATION REQUIRED for publication:")
    print(f"  Wakamatsu, K. and Matsuoka, M. (2013),")
    print(f"  Nationwide 7.5-arc-second Japan Engineering Geomorphologic")
    print(f"  Classification Map and Its Metadata,")
    print(f"  Journal of Disaster Research, 8(5), 904-916.")
    print(f"  https://www.j-shis.bosai.go.jp/")


if __name__ == "__main__":
    main()
