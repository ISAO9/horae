# Copyright (c) 2026 Isao Kurosawa. Released under the MIT License (see LICENSE).
# SPDX-License-Identifier: MIT

"""
================================================================================
[2026-03-17] src/02_fetch_jma_climate.py  (v2)

Purpose:
    Fetch real monthly climate data from JMA open database.
    v2: Uses BeautifulSoup direct HTML parsing.
        pd.read_html with header=[0,1] fails because JMA's table has
        complex colspan/rowspan that creates only 1 parseable line.

    Variables: temp_mean_C, precip_mm, snow_depth_cm, sunshine_h
    Stations : 9 representative stations across Japan
    Period   : 2023-04 to 2025-10

    Output: data/hazard_analysis/jma_climate_cache.csv

    JMA data free for research:
    https://www.jma.go.jp/jma/kishou/info/coment.html
================================================================================
"""

import time
import requests
import numpy as np
import pandas as pd
from pathlib import Path
from bs4 import BeautifulSoup

# =============================================================================
# Configuration
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_CSV   = PROJECT_ROOT / "data" / "hazard_analysis" / "jma_climate_cache.csv"

START_YEAR, START_MONTH_NUM = 2023, 4
END_YEAR,   END_MONTH_NUM   = 2025, 10

# 9 representative JMA stations
JMA_STATIONS = [
    ("Sapporo",   "14", "47412", "Hokkaido"),
    ("Aomori",    "31", "47575", "Tohoku_N"),
    ("Sendai",    "34", "47590", "Tohoku_S"),
    ("Niigata",   "54", "47604", "Hokuriku"),
    ("Tokyo",     "44", "47662", "Kanto"),
    ("Nagoya",    "51", "47636", "Chubu"),
    ("Osaka",     "62", "47772", "Kinki"),
    ("Hiroshima", "67", "47765", "Chugoku"),
    ("Fukuoka",   "82", "47807", "Kyushu"),
]

BASE_URL    = "https://www.data.jma.go.jp/obd/stats/etrn/view/monthly_s1.php"
API_SLEEP   = 1.5
MAX_RETRY   = 3
RETRY_SLEEP = 8.0

# Column positions in JMA monthly_s1 data rows (0-indexed AFTER the month column)
# Based on JMA ETRN monthly_s1 format:
# 0:現地気圧, 1:海面気圧, 2:降水量合計, 3:最大日降水, 4:最大1h, 5:最大10min,
# 6:気温平均, 7:気温最高, 8:気温最低, 9:湿度平均, 10:湿度最小,
# 11:風速平均, 12:最大風速, 13:風向, 14:最大瞬間, 15:風向,
# 16:日照時間, 17:降雪量合計, 18:最大積雪深
COL_PRECIP   = 2
COL_TEMP     = 6
COL_SUNSHINE = 16
COL_SNOW     = 18


def clean_num(s: str) -> float:
    """Parse JMA cell text → float. NaN for missing/special values."""
    s = str(s).strip()
    for bad in ["--", "×", "///", "//", ")", "（", "）", "\u3000", " "]:
        s = s.replace(bad, "")
    s = s.strip()
    if s in ("", "nan", "None", "欠測", "/"):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def fetch_yearly(prec_no: str, block_no: str,
                 year: int, session: requests.Session):
    """
    Fetch JMA monthly stats for one station x year via BeautifulSoup.
    Returns DataFrame[month_num, year, temp_mean_C, precip_mm,
                      snow_depth_cm, sunshine_h] or None.
    """
    params = {"prec_no": prec_no, "block_no": block_no,
               "year": str(year), "month": "", "day": "", "view": "p1"}

    for attempt in range(1, MAX_RETRY + 1):
        try:
            resp = session.get(BASE_URL, params=params, timeout=25)
            resp.raise_for_status()
            resp.encoding = "utf-8"
            soup = BeautifulSoup(resp.text, "lxml")

            # Primary: id="tablefix1"
            table = soup.find("table", {"id": "tablefix1"})
            if table is None:
                # Fallback: largest table by row count
                all_tables = soup.find_all("table")
                if not all_tables:
                    return None
                table = max(all_tables, key=lambda t: len(t.find_all("tr")))

            records = []
            for row in table.find_all("tr"):
                cells = row.find_all(["td", "th"])
                if not cells:
                    continue
                # First cell must be month 1-12
                m = clean_num(cells[0].get_text())
                if np.isnan(m) or not (1 <= m <= 12):
                    continue
                data = [clean_num(c.get_text()) for c in cells[1:]]
                n = len(data)

                def sg(i):
                    return data[i] if i < n else np.nan

                records.append({
                    "month_num":     int(m),
                    "year":          year,
                    "precip_mm":     sg(COL_PRECIP),
                    "temp_mean_C":   sg(COL_TEMP),
                    "sunshine_h":    sg(COL_SUNSHINE),
                    "snow_depth_cm": sg(COL_SNOW),
                })

            if not records:
                return None
            return pd.DataFrame(records)

        except requests.exceptions.RequestException as e:
            if attempt < MAX_RETRY:
                print(f"\n      net retry {attempt}: {e}", end=" ")
                time.sleep(RETRY_SLEEP)
            else:
                print(f"\n      FAILED: {e}", end=" ")
                return None
        except Exception as e:
            if attempt < MAX_RETRY:
                print(f"\n      parse retry {attempt}: {e}", end=" ")
                time.sleep(RETRY_SLEEP)
            else:
                print(f"\n      FAILED: {e}", end=" ")
                return None
    return None


def build_national_index(all_data: dict) -> pd.DataFrame:
    """Average 9 stations into a national monthly climate index."""
    frames = []
    for st_name, df in all_data.items():
        df = df.copy()
        df["station"] = st_name
        df["month"]   = df.apply(
            lambda r: f"{int(r['year']):04d}-{int(r['month_num']):02d}",
            axis=1)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)

    # Filter to analysis period
    def in_period(m):
        y, mo = int(m[:4]), int(m[5:7])
        if y < START_YEAR or y > END_YEAR: return False
        if y == START_YEAR and mo < START_MONTH_NUM: return False
        if y == END_YEAR   and mo > END_MONTH_NUM:   return False
        return True

    combined = combined[combined["month"].apply(in_period)]

    vars_ = ["temp_mean_C", "precip_mm", "snow_depth_cm", "sunshine_h"]
    nat   = (combined.groupby("month")[vars_]
                     .mean()
                     .reset_index()
                     .sort_values("month")
                     .reset_index(drop=True))
    nat["n_stations"] = (combined.groupby("month")["station"]
                                 .nunique()
                                 .reindex(nat["month"])
                                 .values)

    # Per-station columns for regional use
    for st_name, *_ in JMA_STATIONS:
        sub = combined[combined["station"] == st_name]
        for var in vars_:
            nat[f"{var}_{st_name}"] = (sub.groupby("month")[var]
                                          .mean()
                                          .reindex(nat["month"])
                                          .values)
    return nat


def main():
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({
        "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                       "AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"),
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "ja,en;q=0.9",
        "Referer": "https://www.data.jma.go.jp/obd/stats/etrn/",
    })

    years = list(range(START_YEAR, END_YEAR + 1))
    total = len(JMA_STATIONS) * len(years)

    print("=" * 65)
    print("[59d v2] JMA Climate Fetcher (BeautifulSoup)")
    print("=" * 65)
    print(f"  Stations : {len(JMA_STATIONS)}")
    print(f"  Years    : {years}")
    print(f"  ETA      : ~{total * API_SLEEP / 60:.1f} min")
    print()

    all_data  = {}
    req_count = 0

    for st_name, prec_no, block_no, region in JMA_STATIONS:
        print(f"  [{region:10s}] {st_name:10s}")
        st_frames = []

        for year in years:
            req_count += 1
            print(f"    [{req_count:02d}/{total}] {year} ... ", end="", flush=True)
            df = fetch_yearly(prec_no, block_no, year, session)

            if df is not None and not df.empty:
                t_vals = df["temp_mean_C"].dropna()
                print(f"OK  rows={len(df)}  "
                      f"temp={t_vals.mean():.1f}°C avg")
                st_frames.append(df)
            else:
                print("skipped")

            if req_count < total:
                time.sleep(API_SLEEP)

        if st_frames:
            all_data[st_name] = pd.concat(st_frames, ignore_index=True)
        print()

    if not all_data:
        print("[02] No data fetched. Check network/firewall.")
        return

    # Spot-check validation
    if "Tokyo" in all_data:
        df_t = all_data["Tokyo"]
        jan24 = df_t[(df_t["year"] == 2024) & (df_t["month_num"] == 1)]
        if not jan24.empty:
            t = jan24["temp_mean_C"].values[0]
            ok = not np.isnan(t) and (-5 <= t <= 15)
            print(f"  [validation] Tokyo Jan 2024 = {t:.1f}°C "
                  f"({'PASS' if ok else 'CHECK - unexpected value'})")

    print("\n[02] Building national index...")
    nat = build_national_index(all_data)

    if nat.empty:
        print("  Empty — check station data.")
        return

    nat.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"\n[02] Saved → {OUTPUT_CSV}")
    print(f"      Rows    : {len(nat)}")

    # Summary
    print("\n[02] ===== Summary =====")
    szn_map = {12:"DJF",1:"DJF",2:"DJF",3:"MAM",4:"MAM",5:"MAM",
               6:"JJA",7:"JJA",8:"JJA",9:"SON",10:"SON",11:"SON"}
    nat["season"] = nat["month"].apply(
        lambda m: szn_map[int(m.split("-")[1])])

    for var, unit in [("temp_mean_C","°C"), ("precip_mm","mm"),
                       ("snow_depth_cm","cm"), ("sunshine_h","h")]:
        col = nat[var].dropna()
        if len(col) > 0:
            print(f"  {var:20s}: mean={col.mean():6.1f}{unit}  "
                  f"[{col.min():.1f}, {col.max():.1f}]  n={len(col)}")

    print("\n  Seasonal temperature (9-station national mean):")
    for s, exp in [("DJF","2-5°C"), ("MAM","12-16°C"),
                    ("JJA","23-27°C"), ("SON","14-18°C")]:
        sub = nat[nat["season"]==s]["temp_mean_C"].dropna()
        if len(sub):
            flag = "" if sub.mean() > -10 else "  ← CHECK"
            print(f"    {s}: {sub.mean():.1f}°C  (expected {exp}){flag}")

    print(f"\n[02] Next: python src/08_sensitivity_and_correlation.py")


if __name__ == "__main__":
    main()
