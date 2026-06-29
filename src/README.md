# Pipeline manifest

All scripts belong to the BSSA paper pipeline (*Temperature-Dependent Seasonal
Modulation of GMM Residuals*). Files are numbered **01–10 in execution order**.
Paths resolve from `PROJECT_ROOT` (`Path(__file__).parent.parent`); inputs live
under `data/hazard_analysis/`, figures are written to `PDF/`.

## Run order

```
# ── data acquisition (public APIs) ──────────────────────────
01_fetch_usgs_event_catalog.py   USGS ComCat -> data/hazard_analysis/event_catalog.csv
02_fetch_jma_climate.py          JMA monthly -> data/hazard_analysis/jma_climate_cache.csv  (BeautifulSoup)
03_fetch_jshis_vs30.py           J-SHIS Vs30 -> data/hazard_analysis/jshis_vs30_stations.csv
04_inspect_and_build_catalog.py  (optional) monthly-CSV column diagnosis + fallback catalog

# ── analysis ────────────────────────────────────────────────
05_seasonal_bias_trends.py       regional monthly bias time-series (Hokuriku-Tohoku)
06_bias_decomposition.py         bias vs distance / Mw / depth  (shared foundation)
07_seasonal_periodicity.py       CORE: FFT + permutation + ANOVA/Tukey + harmonic + per-station map
08_sensitivity_and_correlation.py robustness (Noto / Mw / distance) + climate & Vs30 correlation

# ── supplementary visualisation ─────────────────────────────
09_national_bias_animation.py    month-by-month bias map -> MP4/GIF (+ PNG frames)
10_integrated_bias_dashboard.py  integrated dashboard panel (full-period + Noto snapshot + trend)
```

## Inter-script dependencies

| script | reads | writes |
|--------|-------|--------|
| `01` | monthly CSVs (`event_id`,`time`) | `event_catalog.csv` |
| `02` | JMA web | `jma_climate_cache.csv` |
| `03` | `station_list.csv` | `jshis_vs30_stations.csv` |
| `06` | monthly CSVs, `event_catalog.csv` | `PDF/06_*.pdf`, `results/06_bias_summary_stats.csv` |
| `07` | monthly CSVs, `station_list.csv` | `PDF/07_*.pdf`, `PDF/harmonic_coefficients.csv` |
| `08` | `harmonic_coefficients.csv`, `jma_climate_cache.csv`, `jshis_vs30_stations.csv`, `event_catalog.csv` | `PDF/08_*.pdf`, `results/08_sensitivity_stats.csv` |
| `09`, `10` | monthly CSVs, `station_list.csv` | `PDF/09_*`, `PDF/10_*` |

> `07` writes `harmonic_coefficients.csv` into `PDF/`; `08` reads it from there.
> The artifact name is number-agnostic, so renumbering scripts will not break the link.

## Conventions

Numbered scripts; SPDX/copyright + docstring header on each; `PROJECT_ROOT`-relative
paths; figures as vector PDF on a white background, English labels, legends placed
so they do not overlap the data.

## Optional dependencies (degrade gracefully)

- `statsmodels` -> Tukey HSD in `07` (skipped with a notice if missing)
- `scikit-posthocs` -> Dunn pairwise in `06`
- `cartopy` -> publication maps in `07`/`09`/`10` (scatter fallback otherwise)
- `ffmpeg` binary + `pillow` -> MP4 in `09` (GIF + PNG frames otherwise)
