# Data sources and schemas

All primary data come from **public** providers. This directory is intentionally
kept out of version control (see `.gitignore`); the files below are either
fetched by the scripts or available from the author on reasonable request.
Last accessed: **June 2026**.

---

## 1. Earthquake metadata — USGS ANSS ComCat

- Endpoint: `https://earthquake.usgs.gov/fdsnws/event/1/`
- Access: open API.
- Used for: hypocentral parameters (lat, lon, depth) and moment magnitude for
  all 1,869 events; hypocentral-distance and magnitude/depth stratification.
- Built by `src/01_fetch_usgs_event_catalog.py` into `data/hazard_analysis/event_catalog.csv`.

**`event_catalog.csv` columns**

| column | unit | description |
|--------|------|-------------|
| `event_id` | – | USGS event identifier |
| `origin_time` | UTC | event origin time |
| `latitude` | °N | epicentre latitude |
| `longitude` | °E | epicentre longitude |
| `depth` | km | focal depth |
| `mw` | – | moment magnitude |

---

## 2. Meteorological data — Japan Meteorological Agency (JMA)

- Portal: `https://www.data.jma.go.jp/`  (monthly statistics:
  `https://www.data.jma.go.jp/obd/stats/etrn/`)
- Access: open.
- Used for: monthly mean temperature, total precipitation, and maximum snow
  depth at nine representative stations (Sapporo, Aomori, Sendai, Niigata,
  Tokyo, Nagoya, Osaka, Hiroshima, Fukuoka); a national index is the simple
  mean across the nine.
- Fetched by `src/02_fetch_jma_climate.py`.

---

## 3. Site V<sub>S30</sub> — J-SHIS V2 (NIED)

- Web API: `https://www.j-shis.bosai.go.jp/`
  (shallow-subsurface mesh:
  `https://www.j-shis.bosai.go.jp/map/api/sstrct/V2/meshinfo.geojson?position={lon},{lat}&epsg=4301`)
- Access: open API. Citation required (see below).
- Fetched by `src/03_fetch_jshis_vs30.py` into
  `data/hazard_analysis/jshis_vs30_stations.csv`.

**`jshis_vs30_stations.csv` columns**

| column | unit | description |
|--------|------|-------------|
| `station` | – | station code |
| `latitude` | °N | station latitude |
| `longitude` | °E | station longitude |
| `elevation` | m | station elevation (if available) |
| `vs30` | m/s | time-averaged shear velocity in upper 30 m (J-SHIS `AVS`) |
| `arv` | – | amplification ratio vs Vs=400 m/s (J-SHIS `ARV`) |
| `jcode` | – | engineering geomorphologic class code (1–26) |
| `jname` | – | class name |
| `vs30_class` | – | NEHRP-style class derived from `vs30` |
| `vs30_source` | – | `J-SHIS/AVS`, `J-SHIS/JCODE`, or `elevation_proxy` |

> **Required citation:** Wakamatsu, K. and Matsuoka, M. (2013). Nationwide
> 7.5-arc-second Japan Engineering Geomorphologic Classification Map and its
> Metadata. *J. Disaster Res.* **8**(5), 904–916.

---

## 4. Monthly GMM result files (station–event residuals)

- Not bundled (large). Available from the author on reasonable request.
- Location: `data/hazard_analysis/monthly_results/YYYY-MM.csv` (one file per month).
- The site bias is `b = actual − pred` in base-10 log units
  (`actual` = ln IM_obs, `pred` = ln IM_pred); monthly mean bias = average over
  all station–event pairs in a month.

**Per-file schema consumed by `52` / `57` / `58` / `59` / `55` / `56`**

| column | unit | description |
|--------|------|-------------|
| `station` | – | station code (e.g. `WNNH`) |
| `event_id` | – | USGS event identifier |
| `time` | UTC | event origin time |
| `actual` | log₁₀ | observed intensity (ln IM_obs) |
| `pred` | log₁₀ | GMM prediction (ln IM_pred) |
| `event_lat`,`event_lon`,`depth`,`mw` | – | optional event metadata (else taken from `event_catalog.csv`) |

Station coordinates and region come from `station_list.csv` (Section 5); event
hypocentre/magnitude come from `event_catalog.csv` (Section 1) when not embedded.

## 5. Station list

`data/hazard_analysis/station_list.csv` (input to `05`, `07`, `09`, `10`, `03`).
Station codes appear as `N.WNNH` here and as `WNNH` in the monthly result files;
the scripts normalise via `name.split('.')[-1]`.

| column | unit | description |
|--------|------|-------------|
| `name` | – | station code, dot-prefixed (e.g. `N.WNNH`) |
| `latitude` | °N | station latitude |
| `longitude` | °E | station longitude |
| `elevation` | m | station elevation |

## 6. JMA climate cache (built by `02`)

`data/hazard_analysis/jma_climate_cache.csv` — national monthly index plus
per-station columns.

| column | unit | description |
|--------|------|-------------|
| `month` | YYYY-MM | calendar month |
| `temp_mean_C` | °C | 9-station mean temperature |
| `precip_mm` | mm | total precipitation |
| `snow_depth_cm` | cm | max snow depth |
| `sunshine_h` | h | sunshine hours |
| `<var>_<Station>` | – | per-station columns for regional use |
