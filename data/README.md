> **NOTICE (October 2026): the analysis in this repository has been withdrawn and must not be used.**
> The data product behind the originally submitted manuscript (BSSA-D-26-00187) was found to be
> defective (its "predictions" came from a machine-learning model rather than a ground-motion
> model, its "observations" were count amplitudes rather than intensity measures, and its rows
> were duplicated). The analysis was rebuilt from raw NIED K-NET/KiK-net waveforms and is
> archived at https://doi.org/10.5281/zenodo.23086072.

# Data sources and schemas (withdrawn first analysis)

This file documents the inputs of the **withdrawn** first analysis. It is kept as a historical record only.
The `data/` directory is intentionally excluded from version control (see `.gitignore`).
Last accessed: **June 2026**.

---

## 1. Earthquake metadata: USGS ANSS ComCat

- Endpoint: `https://earthquake.usgs.gov/fdsnws/event/1/` (open API).
- Used for hypocentral parameters (latitude, longitude, depth) and moment magnitude of 1,869 events.
- Built by `src/01_fetch_usgs_event_catalog.py` into `data/hazard_analysis/event_catalog.csv`.

| column | unit | description |
|--------|------|-------------|
| `event_id` | – | USGS event identifier |
| `origin_time` | UTC | event origin time |
| `latitude` | °N | epicentre latitude |
| `longitude` | °E | epicentre longitude |
| `depth` | km | focal depth |
| `mw` | – | moment magnitude |

## 2. Meteorological data: Japan Meteorological Agency (JMA)

- Portal: `https://www.data.jma.go.jp/` (monthly statistics: `https://www.data.jma.go.jp/obd/stats/etrn/`), open.
- Monthly mean temperature, total precipitation and maximum snow depth at nine stations
  (Sapporo, Aomori, Sendai, Niigata, Tokyo, Nagoya, Osaka, Hiroshima, Fukuoka); the national index is their simple mean.
- Fetched by `src/02_fetch_jma_climate.py` into `data/hazard_analysis/jma_climate_cache.csv`
  (columns `month`, `temp_mean_C`, `precip_mm`, `snow_depth_cm`, `sunshine_h`, and per-station columns).

## 3. Site V<sub>S30</sub>: J-SHIS V2 (NIED)

- Web API: `https://www.j-shis.bosai.go.jp/` (shallow-subsurface mesh
  `https://www.j-shis.bosai.go.jp/map/api/sstrct/V2/meshinfo.geojson?position={lon},{lat}&epsg=4301`), open; citation required.
- Fetched by `src/03_fetch_jshis_vs30.py` into `data/hazard_analysis/jshis_vs30_stations.csv`
  (columns `station`, `latitude`, `longitude`, `elevation`, `vs30`, `arv`, `jcode`, `jname`, `vs30_class`, `vs30_source`).

> **Required citation:** Wakamatsu, K. and Matsuoka, M. (2013). Nationwide 7.5-arc-second Japan Engineering
> Geomorphologic Classification Map and its Metadata. *J. Disaster Res.* **8**(5), 904–916.

## 4. Monthly GMM result files (withdrawn data product)

These files were **defective and are withdrawn. They are not distributed and are not available on request.**
The withdrawn scripts expected one file per month, `data/hazard_analysis/monthly_results/YYYY-MM.csv`, with the columns
`station`, `event_id`, `time`, `actual`, `pred` and optional event metadata. Neither `actual` nor `pred`
was a valid intensity measure or ground-motion-model prediction (see the notice above), so no quantity derived from
these files is valid.

## 5. Station list

`data/hazard_analysis/station_list.csv` (columns `name`, `latitude`, `longitude`, `elevation`) lists the stations
used by the withdrawn scripts. Codes appear as `N.WNNH` here and as `WNNH` in the monthly files.

## Current data and code

The rebuilt analysis, based on raw NIED K-NET/KiK-net waveforms, is archived at
https://doi.org/10.5281/zenodo.23086072.
