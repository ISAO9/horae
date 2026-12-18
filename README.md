NOTICE (2026): the analysis in this record has been withdrawn and must not be used.
The data product behind the originally submitted manuscript (BSSA-D-26-00187) was found to be
defective (its "predictions" came from a machine-learning model rather than a ground-motion
model, its "observations" were count amplitudes rather than intensity measures, and its rows
were duplicated). The analysis was rebuilt from raw NIED K-NET/KiK-net waveforms and is
archived at https://doi.org/10.5281/zenodo.23086072.


# HORAE — Seasonal Modulation of GMM Residuals across Japan

[![DOI](https://img.shields.io/badge/DOI-pending-lightgrey.svg)](https://zenodo.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Analysis code accompanying the manuscript:

> **Temperature-Dependent Seasonal Modulation of Seismic Ground Motion Model
> Residuals: Evidence from 29 Million Records across Japan.**
> I. Kurosawa, submitted to *Bulletin of the Seismological Society of America* (BSSA), 2026.

*HORAE* (Greek: Ὧραι, the goddesses of the seasons and the natural divisions of
time) is the codename for the pipeline that detects and quantifies the **annual
modulation of ground motion model (GMM) site residuals** in Japan.

---

## What this repository does

From monthly-aggregated GMM site residuals (29,331,700 station–event pairs,
773 stations, April 2023 – October 2025) the pipeline:

1. Builds national / regional / per-station monthly mean-bias time-series.
2. Decomposes bias by hypocentral distance, magnitude, and depth.
3. Computes the power spectrum and tests the dominant period (permutation test).
4. Fits an annual + semi-annual harmonic
   `y(t) = μ + A₁·cos(2πt/12 + φ₁) + A₂·cos(2πt/6 + φ₂)`.
5. Tests seasonal differences (one-way ANOVA + Tukey HSD).
6. Correlates the bias with JMA temperature / precipitation / snow depth and
   with static V<sub>S30</sub> from J-SHIS, and runs robustness checks (Noto-2024
   removal, magnitude and distance stratification).
7. Produces the publication figures (PDF) and statistics tables.

**Headline result:** a robust annual harmonic (A₁ = 0.0158 ± 0.0016 log₁₀,
R² = 0.795); winter residuals more negative than summer (≈7% swing); temperature
is the dominant predictor at zero lag (r = +0.867); per-station amplitude is
**uncorrelated with V<sub>S30</sub>** (r = −0.029) — a shallow thermal mechanism
rather than static site classification.

---

## Repository layout

```
horae/
├── README.md   LICENSE   CITATION.cff   .zenodo.json
├── pyproject.toml   requirements.txt   .gitignore
├── data/
│   └── README.md                       data sources, schemas, how to obtain
├── src/
│   ├── README.md                       pipeline manifest + run order
│   ├── 01_fetch_usgs_event_catalog.py   USGS ComCat -> event_catalog.csv
│   ├── 02_fetch_jma_climate.py          JMA monthly climate (BeautifulSoup)
│   ├── 03_fetch_jshis_vs30.py           J-SHIS Vs30 fetcher
│   ├── 04_inspect_and_build_catalog.py  monthly-CSV column diagnosis (optional)
│   ├── 05_seasonal_bias_trends.py       regional monthly bias time-series
│   ├── 06_bias_decomposition.py         bias vs distance / Mw / depth
│   ├── 07_seasonal_periodicity.py      CORE seasonal analysis + figures
│   ├── 08_sensitivity_and_correlation.py robustness + climate/Vs30 correlation
│   ├── 09_national_bias_animation.py   month-by-month bias map (MP4/GIF)
│   └── 10_integrated_bias_dashboard.py integrated dashboard panel
├── PDF/        figure outputs (created at run time)
└── results/    derived CSV tables
```

---

## Setup (with [uv](https://docs.astral.sh/uv/))

```bash
uv venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

(plain pip: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`)

---

## Running the pipeline

Place the monthly result files under `data/hazard_analysis/monthly_results/`
and the station list at `data/hazard_analysis/station_list.csv`
(see [`data/README.md`](data/README.md) for schemas), then:

```bash
# 1. acquire metadata (public APIs)
python src/01_fetch_usgs_event_catalog.py      # earthquake catalog
python src/02_fetch_jma_climate.py             # JMA climate
python src/03_fetch_jshis_vs30.py              # J-SHIS Vs30

# 2. analysis
python src/05_seasonal_bias_trends.py
python src/06_bias_decomposition.py
python src/07_seasonal_periodicity.py          # core; writes harmonic_coefficients.csv
python src/08_sensitivity_and_correlation.py   # consumes 07 output + climate + Vs30

# 3. supplementary visuals
python src/09_national_bias_animation.py       # needs ffmpeg for MP4 (else GIF)
python src/10_integrated_bias_dashboard.py
```

The monthly residual files are large and are released on reasonable request to
the author rather than bundled here.

---

## Data

All primary inputs are **public**. See [`data/README.md`](data/README.md) for
endpoints, last-accessed dates, and schemas.

| Source | What | Access |
|--------|------|--------|
| USGS ANSS ComCat | Earthquake metadata (1,869 events) | open API |
| JMA open data portal | Monthly temperature / precipitation / snow depth | open |
| J-SHIS V2 (NIED) | Station V<sub>S30</sub> (771/773 stations) | open API |
| Monthly GMM result files | Station–event residuals | from the author on request |

> J-SHIS V<sub>S30</sub> use requires citing Wakamatsu & Matsuoka (2013);
> see `data/README.md` and `src/03_fetch_jshis_vs30.py`.

---

## Citing

Please cite both the software (Zenodo DOI in [`CITATION.cff`](CITATION.cff)) and
the BSSA article once published.

## License

Code under the [MIT License](LICENSE). Third-party data retain their providers'
licenses and citation requirements (USGS, JMA, NIED/J-SHIS).
