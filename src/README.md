> **NOTICE (October 2026): the analysis in this repository has been withdrawn and must not be used.**
> The data product behind the originally submitted manuscript (BSSA-D-26-00187) was found to be
> defective (its "predictions" came from a machine-learning model rather than a ground-motion
> model, its "observations" were count amplitudes rather than intensity measures, and its rows
> were duplicated). The analysis was rebuilt from raw NIED K-NET/KiK-net waveforms and is
> archived at https://doi.org/10.5281/zenodo.23086072.

# Pipeline manifest (withdrawn first analysis)

All scripts belong to the **withdrawn** first analysis. They are kept as a historical record and must not be used
to produce results. Files are numbered 01–10 in execution order. Paths resolve from `PROJECT_ROOT`
(`Path(__file__).parent.parent`); inputs live under `data/hazard_analysis/`, figures are written to `PDF/`.

## Run order (historical)

```
# data acquisition (public APIs)
01_fetch_usgs_event_catalog.py    USGS ComCat -> data/hazard_analysis/event_catalog.csv
02_fetch_jma_climate.py           JMA monthly -> data/hazard_analysis/jma_climate_cache.csv
03_fetch_jshis_vs30.py            J-SHIS Vs30 -> data/hazard_analysis/jshis_vs30_stations.csv
04_inspect_and_build_catalog.py   (optional) monthly-CSV column diagnosis + fallback catalog

# analysis
05_seasonal_bias_trends.py        regional monthly bias time-series
06_bias_decomposition.py          bias vs distance / Mw / depth
07_seasonal_periodicity.py        FFT + permutation + ANOVA/Tukey + harmonic + per-station map
08_sensitivity_and_correlation.py robustness + climate and Vs30 correlation

# supplementary visualisation
09_national_bias_animation.py     month-by-month bias map
10_integrated_bias_dashboard.py   integrated dashboard panel
```

## Inter-script dependencies

| script | reads | writes |
|--------|-------|--------|
| `01` | monthly CSVs (`event_id`, `time`) | `event_catalog.csv` |
| `02` | JMA web | `jma_climate_cache.csv` |
| `03` | `station_list.csv` | `jshis_vs30_stations.csv` |
| `06` | monthly CSVs, `event_catalog.csv` | `PDF/06_*.pdf`, `results/06_bias_summary_stats.csv` |
| `07` | monthly CSVs, `station_list.csv` | `PDF/07_*.pdf`, `PDF/harmonic_coefficients.csv` |
| `08` | `harmonic_coefficients.csv`, `jma_climate_cache.csv`, `jshis_vs30_stations.csv`, `event_catalog.csv` | `PDF/08_*.pdf`, `results/08_sensitivity_stats.csv` |
| `09`, `10` | monthly CSVs, `station_list.csv` | `PDF/09_*`, `PDF/10_*` |

The monthly CSVs are the withdrawn data product and are not available (see `data/README.md`).

## Current analysis

The rebuilt analysis is archived at https://doi.org/10.5281/zenodo.23086072.
