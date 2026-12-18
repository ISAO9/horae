> **NOTICE (October 2026): the analysis in this repository has been withdrawn and must not be used.**
> The data product behind the originally submitted manuscript (BSSA-D-26-00187) was found to be
> defective (its "predictions" came from a machine-learning model rather than a ground-motion
> model, its "observations" were count amplitudes rather than intensity measures, and its rows
> were duplicated). The analysis was rebuilt from raw NIED K-NET/KiK-net waveforms and is
> archived at https://doi.org/10.5281/zenodo.23086072.

# HORAE (withdrawn first analysis)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This repository holds the code of the **first, withdrawn** HORAE analysis. It is kept only as a record.
**No result produced by this code (including every number, figure and table derived from the
earlier data product) may be used or cited.**

The current code, data products and results are archived at
**https://doi.org/10.5281/zenodo.23086072**. Please cite that record, and the BSSA article once published.

*HORAE* (Greek: Ὧραι, the goddesses of the seasons) is the codename for the pipeline that studies the
annual modulation of ground motion model (GMM) site residuals in Japan.

---

## What this repository contained (historical)

The withdrawn pipeline started from monthly-aggregated GMM site residuals of the defective data
product and applied: monthly bias time-series, decomposition by distance / magnitude / depth,
a power spectrum with a permutation test, an annual + semi-annual harmonic fit, seasonal ANOVA,
and correlation with JMA climate and J-SHIS V<sub>S30</sub>.
Because its inputs were defective, none of its outputs is valid.

## Repository layout (historical)

```
horae/
├── README.md   LICENSE   CITATION.cff   .zenodo.json
├── pyproject.toml   requirements.txt   .gitignore
├── data/README.md
├── src/            scripts 01-10 of the withdrawn pipeline
├── PDF/            figure outputs (created at run time)
└── results/        derived tables of the withdrawn analysis
```

## License

Code under the [MIT License](LICENSE). Third-party data retain their providers'
licenses and citation requirements (USGS, JMA, NIED/J-SHIS).
