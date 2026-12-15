# BC Wildfire. Predicting Wildfire Occurrence in British Columbia

**Course project:** CSCI 6686/6886 Big Data Analytics, Fairleigh Dickinson University (Vancouver), Fall 2026
**Instructor:** the course instructor
**Team:** two members
**Final submission:** 15 December 2026 · **Presentation:** date to confirm

## The question

Using daily weather, the Fire Weather Index (FWI) codes, including the slow drought codes (DC, DMC), can we predict whether a wildfire will start in a given area tomorrow?

In the form we actually built:

> **BC divided into 0.25° squares (about 25 km), predicting which squares are at risk of a fire starting tomorrow, 1 day ahead.**

Each square × day is one row. The label is 1 if at least one fire started in that square the next day, 0 otherwise. The old question, whether a fire that started grows past 200 ha, is kept only as a stretch analysis, not the main question.

## What we found

The headline result, from the once-only test on 2024:

- **Union random forest caught 1,150 of 1,261 fires (91.2%)**, missing 111. Precision 0.010, about 1 in 100 alarms is a real fire.
- **Global random forest caught 1,124 (89.1%)**, with the best ranking in the project (PR-AUC 0.029, ROC-AUC 0.912).
- The misses follow the mix of fires, not one cause: 74 lightning, 35 human missed, and the per-fire miss rates are nearly equal (8.5% vs 9.5%).
- The scores are a ranking, not a probability. A score of 0.9 does not mean a 90% chance of fire, in the top score bin, only 3.3% of square-days had a fire.

Two things made the model better, and both were about the spark, not the weather. Roads and population (for human fires) and storm CAPE (for lightning fires) each helped exactly the cause they were built for. The honest limit has not moved: about 1 in 100 alarms is real, because the weather before a fire and the weather before a non-fire still look almost the same.

Full numbers for every run are in `docs/model-runs-summary.md`.

## Why this is a Big Data project

The fire list on its own is not big: NFDB has 448,618 fires Canada-wide, only 15,308 in BC in 2015–2024. The volume comes from the weather side, about 2,900 BC land squares × 214 fire-season days × 10 years ≈ **6.2 million square-days** of gridded FWI data, plus tens of millions of station observations used for validation. The project shows how to manage genuinely large data with a distributed tool (PySpark) and then analyse it with machine learning, not just run a model on a small CSV.

## Data

Five datasets feed the model. The rest are for validation, cross-checking, or drawing the map.

| Dataset | Role | Source |
|---|---|---|
| **ERA5-FWI-SN gridded FWI** | Main weather input, daily FFMC, DMC, DC, ISI, BUI, FWI, DSR for every 0.25° square | ESCER, UQAM, via Borealis Dataverse, DOI 10.5683/SP3/4B18XZ. Canada-only, 1950–present, NetCDF, ~25 MB per file; 70 files ≈ 1.7 GB for 2015–2024. Described in Benoit et al., *Earth Syst. Sci. Data* 18, 5995–6015, 2026, doi:10.5194/essd-18-5995-2026. |
| **NFDB fire points** | Labels, one row per confirmed fire, with latitude, longitude and report date | CWFIS / Natural Resources Canada. 448,618 fires Canada-wide; 15,308 in BC 2015–2024 (14,980 in Apr–Oct). |
| **ERA5 storm data (CAPE + convective rain)** | Lightning-ignition evidence, daily max CAPE and convective rain, with 7- and 14-day lookbacks | Copernicus Climate Data Store (`reanalysis-era5-single-levels`), hourly, Mar–Oct 2015–2024, 20 files. |
| **BC Digital Road Atlas** | Human-ignition evidence, distance to the nearest road, road length per square | BC Data Catalogue, File Geodatabase, ~297 MB, 1,080,540 road segments. |
| **WorldPop Canada 2020** | Human-ignition evidence, people per square, and per square plus its 8 neighbours | WorldPop, GeoTIFF, ~100 m, DOI 10.5258/SOTON/WP00645, CC BY 4.0. |
| CWFIS station FWI observations | Validation only, checks the gridded FWI against real station measurements | CWFIS / Natural Resources Canada. 2024 file: 632,186 rows Canada-wide, 82,965 from 370 BC stations. |
| BC Wildfire fire incident locations (historical) | Cross-check only, compares against the NFDB labels | BC Data Catalogue. 27,835 incidents 2015–2024, of which 15,319 are real fires (vs NFDB's 15,308); 45% are non-fire types such as nuisance fires and smoke chases, so it is not used as training data. |
| BCWS fire centre boundaries | Regions for the map and the results, the six fire centres | BC Data Catalogue, GeoJSON, 6 centres. |
| ERA5 weather and soil moisture | Not used, temperature, humidity, wind and rain are already inside the FWI codes; soil moisture was left for a later phase | Copernicus Climate Data Store. |

**Data is not committed to this repo.** The files are large (gigabytes) and some are downloaded on demand. See `docs/data-source-readme.md` for the full audit, real counts from files actually opened, in plain English, and `src/data/` for the download scripts.

Do **not** use the Zenodo "Global Fire Weather Indices" dataset as the gridded FWI source: its files end in 2018 and are global (~440 MB each), so they cannot cover 2019–2024.

## Tech stack

- **Python**, the language for everything
- **Apache Spark via PySpark (MLlib)**, cleaning, joining, aggregating, and modelling at scale. Models: logistic regression, decision tree, random forest, vs an always-predict-"no fire" baseline
- **XGBoost (plain Python, not Spark MLlib)**, gradient boosting, tested on validation and once on 2024: union recall 0.778, precision 0.014, reported beside the random forest headline
- **Pandas**, only as the single-machine comparison in the Spark vs Pandas scaling experiment (25% / 50% / 100% of the data)
- **xarray + netCDF4**, opening NetCDF files and flattening them to rows (PySpark cannot read NetCDF directly)
- **Parquet**, the storage format for the flattened data and the joined square-day panel
- **Jupyter**, exploration and the audit notebooks
- No database is used: files on disk plus Spark DataFrames are the storage. See the plan for why.

## Project structure

```
BC_WildFire/
├── README.md                 # this file
├── requirements.txt          # Python dependencies
├── data/
│   ├── raw/                  # downloaded files, exactly as received, never edit
│   ├── interim/              # intermediate outputs (flattened per-variable tables)
│   ├── processed/            # the joined square-day panel (Parquet) the model trains on
│   └── external/             # reference data (e.g. fire-centre boundaries)
├── notebooks/
│   ├── 01_data_audit.ipynb   # Step 1: exploring and counting each dataset
│   └── 02_exploration.ipynb  # Step 2: what the panel looks like before modelling
├── src/
│   ├── data/                 # download, cleaning and panel-building scripts
│   ├── features/             # lag features, human features (roads/population), storm features (CAPE)
│   ├── models/               # training scripts (logistic regression, tree, forest, XGBoost, scaling)
│   └── evaluation/           # metrics, by-region false negatives, risk maps
├── reports/
│   ├── *.csv                 # validation and test results, scaling times, alarms by fire centre
│   └── figures/              # charts, scaling chart, risk map for 2024-07-21
└── docs/
    ├── plan.md               # the full project plan (living document)
    ├── data-source-readme.md # every data source, in plain English, with audit numbers
    └── model-runs-summary.md # every model run: features, why, output, what it meant
```

**Why this layout?** A data-science project has three kinds of things that must never be mixed up: data as it arrived (`data/raw`, read-only), code that transforms it (`src/`, versioned), and results (`reports/`). Notebooks are for exploring and learning; anything used twice moves into `src/` so it can be re-run. If you change `data/raw`, you can no longer prove what your results came from, so you don't.

## Getting started

```bash
# 1. Clone the repo
git clone https://github.com/Yatish84/BC_WildFire.git
cd BC_WildFire

# 2. Create and activate a virtual environment (Python 3.11+)
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Java is required for Spark (check with: java -version)
#    macOS: brew install openjdk@17

# 5. Download the data (see docs/data-source-readme.md for the sources)
#    The scripts in src/data/ fetch the NFDB file and the ERA5-FWI-SN files
#    into data/raw/. Large files are git-ignored and never committed.
```

## Workflow (what actually happened)

| When | Step | What | Status |
|---|---|---|---|
| 9–12 Nov | **1, Data audit** | Download each dataset, open the real files, count rows/columns/missing values, check BC coverage. Prove Spark reads one FWI file. | ![Done](https://img.shields.io/badge/status-done-brightgreen) |
| 13–18 Nov | **2, Cleaning + panel** | Grid assignment, FWI cleaning, lag features, square-day panel with 1-day-ahead labels, saved as Parquet. | ![Done](https://img.shields.io/badge/status-done-brightgreen) |
| 13–16 Nov | **3, Modelling** | Baseline + logistic regression + decision tree + random forest in PySpark MLlib, time-ordered splits (train ≤2021, validate 2022–23, test 2024). Cause split, human features, storm features, XGBoost on validation. | ![Done](https://img.shields.io/badge/status-done-brightgreen) |
| 16–21 Nov | **4, Evaluation + scaling** | Final test evaluation, false negatives by region and month, calibration, risk map, Spark vs Pandas at 25/50/100%. | ![Done](https://img.shields.io/badge/status-done-brightgreen) |
| 1–15 Dec | **5, Report + demo** | Deliverable 2: report, repo, viva/demo. | ![In progress](https://img.shields.io/badge/status-in%20progress-yellow) |

## Evaluation

Time-ordered splits only, never shuffle randomly, and never use weather after the prediction day. Judged on recall on fire days, precision, F1 and PR-AUC (never accuracy alone, well over 99% of square-days have no fire), plus the false-negative rate by region (north / south / coastal / interior) and by month. A weak but honestly evaluated model is a reportable result; do not tune the threshold on the test set.

## Status

**Step 1 complete (10 Nov 2026)**, data audit done, and the Spark proof passed: xarray flattened 494,049 rows from the 2023 FWI file and Spark counted 494,049 rows back. Environment is local PySpark on macOS (Java 17).

**Step 2 complete (11 Nov 2026)**, the full square-day panel is built and checked: `data/processed/panel_2015-2024.parquet` (272.1 MB), **4,672,823 rows**, every BC 0.25° square × every fire-season day, 2015–2024, with all seven FWI codes (FFMC, DMC, DC, ISI, BUI, FWI, DSR) and a 1-day-ahead label. `fire_next_day = 1` on **11,307 rows (0.242%)**; 0 rows have any FWI code missing. Fires are assigned to the nearest 0.25° grid point. Honest limit: 1,676 of 12,983 fire square-days (12.9%) have no panel row the day before the fire, so recall is capped at 87.1% before modelling. Spark re-read the panel and confirmed every count.

**Step 3 complete (16 Nov 2026)**, nine model runs on validation 2022–23, from FWI-only (Run 1) through lags, location, per-region models, the cause split, human features (Run 6) and storm features (Run 7), to XGBoost (Run 9). The full 26-feature panel (`panel_causes_lags_2015-2024.parquet`) carries 7 FWI codes + 5 lags + lat/lon + 4 human features + 8 storm features. The once-only test on 2024 (Run 8) is done: union random forest recall 0.912, precision 0.010. See `docs/model-runs-summary.md` for every run.

**Step 4 complete (21 Nov 2026)**, scaling experiment (Pandas ~2× faster than Spark at 3.2M rows on one machine; more data buys recall in both engines), risk map for 2024-07-21 (87 fires that day, 86 caught, 1 missed), and the Phase 1 analysis: the misses are a spring problem (May/June ~25% missed, July/August ~5%), North-Coastal is the weak spot (25 of 40 missed, small numbers), and the scores are rankings, not probabilities.

**Step 5, Deliverable 2 (Dec 2026)**, report written, repo updated, viva/demo date to confirm. The XGBoost test on 2024 was run on 12 Dec: union recall 0.778 (981 of 1,261 caught, 280 missed), precision 0.014, F1 0.028, 68,958 alarms. It ranks slightly better than the random forest (any-fire PR-AUC 0.033 vs 0.029) but misses 169 more fires, so the union random forest remains the headline and both 2024 results are reported side by side. The ECCC enquiry for real lightning-strike data (sent 16 Nov) got no reply by 1 Dec, so that filter is dropped and the report says so.

## Licence

MIT, see `LICENSE`.
