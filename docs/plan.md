# BC Wildfire Occurrence. Big Data Analytics Project Plan

**Course:** FDU Vancouver, CSCI 6686 Big Data Analytics
**Team:** two members
**Status:** Updated 1 Dec 2026. This file is the living plan, it is updated as we brainstorm and as decisions are made. **Steps 1–4 complete. Phase 1 analysis closed 21 Nov 2026. Final model agreed: union random forest (2024 recall 0.912). Next: GitHub push, then the D2 report.**
**Final submission:** 9 Dec 2026 (safe date, the D2 brief says 10 Dec at 9pm; confirm with the course instructor)
**Presentation:** 10 Dec 2026

**Goal, in plain words:** show how to manage genuinely large data with a distributed tool (PySpark), and then analyse it with machine learning, not just run a model on a small CSV.

---

## Change log

| Date | Change |
|---|---|
| 9 Nov 2026 | First plan written from the in-class form. Deliverable 1 (proposal + slides, due 29 Oct) was AI-generated from the in-class form and is not treated as a reliable record. |
| 9 Nov 2026 | **Question corrected:** we clarified the intended question is **occurrence prediction, not escalation**. The in-class form worded it as "will a detected fire escalate past 200 ha?", that is not what the team meant to answer. Escalation is kept only as a stretch analysis. |
| 9 Nov 2026 | **Spatial unit approved:** a map of BC divided into grid squares (0.25°, about 25 km), predicting which squares are at risk tomorrow, not fire centres. Primary weather source is therefore ERA5 gridded FWI, not station aggregation. |
| 9 Nov 2026 | **ERA5 source resolved:** Zenodo NRCan FWI files end in 2018 and are global (~440 MB/year/variable), so they cannot cover 2015–2024. **ERA5-FWI-SN chosen instead**, Canada-only, 1950–2025, ~25 MB/file, 70 files ≈ 1.7 GB for 2015–2024, verified by opening the 2023 FWI file. See Appendix B. Plan §2.1 and §1.4 updated to match; the data-preparation brief was rewritten to the corrected grid version (see `workspace/big-data-bhupinder-brief.md`). |
| 9 Nov 2026 | **Literature:** added the peer-reviewed paper describing ERA5-FWI-SN, Benoit et al., *Earth Syst. Sci. Data*, 18, 5995–6015, 2026 (doi: 10.5194/essd-18-5995-2026), as literature item 3 in §6 and as the full citation in the data-source readme §2. The paper's dataset DOI (10.5683/SP3/4B18XZ) is the one already in the plan. |
| 10 Nov 2026 | **Step 1 complete:** Spark proof passed, xarray flattened 494,049 rows and Spark counted 494,049 rows. Fixes needed on the way: Java 17 installed (the local machine had Java 11) and the date stored as text so Spark can read the Parquet file. Repo in sync with GitHub (3 commits: initial setup, `.gitignore` fix, Spark proof fix). **Step 2 started:** we set out to download the remaining ERA5 files and build the full panel; resumable download script created at `src/data/download_era5_fwi.py` (70 files, 7 variables × 2015–2024, 1,692 MB). **Decisions resolved (§9):** local PySpark on the local machine (no Databricks/Colab fallback needed) and the GitHub repo https://github.com/Yatish84/BC_WildFire.git. Still open: teammate agreement on the 2015–2024 period, and Phase 2 variables. |
| 11 Nov 2026 | **Step 2 complete:** full panel built, `data/processed/panel_2015-2024.parquet` (272.1 MB), **4,672,823 square-days**, columns date/latitude/longitude + 7 FWI codes + `fire_next_day` + `fire_same_day`. `fire_next_day = 1` on 11,307 rows (0.242%); `fire_same_day = 1` on 11,344. Coverage: 12,983 fire square-days in 2015-04-01 to 2024-11-01, of which 1,676 (12.9%) have no panel row the day before the fire, so recall is capped at 87.1% before modelling. Rows with any FWI code missing: 0 (all seven codes move together). Two fixes on the way: NFDB download script added (`src/data/download_nfdb.py`); panel join bug fixed (years for one variable must be stacked before the seven variables are joined side by side). Grid rule decided: fires assigned to the nearest 0.25° grid point. Next: check the panel in Spark (`src/data/check_panel_spark.py`), then Step 3 modelling. |
| 13–16 Nov 2026 | **Step 3 complete:** nine model runs on validation 2022–23, FWI-only, lags, location, per-region models, the cause split (lightning vs human), human features (roads + population), storm features (CAPE), and XGBoost. Full 26-feature panel built (`panel_causes_lags_2015-2024.parquet`). **Once-only test on 2024 (Run 8) done 15 Nov:** union random forest caught 1,150 of 1,261 fires (recall 0.912, precision 0.010); global random forest 0.891 recall, PR-AUC 0.029. Final model agreed: union RF as the headline, global RF alongside. XGBoost won on validation F1 (0.033) but lost on recall, so its 2024 test is an open call, not automatic. |
| 16 Nov 2026 | **Step 4 (scaling + risk map) complete:** Spark vs Pandas at 25/50/100%, Pandas ~2× faster at 3.2M rows on one machine; more data buys recall in both engines. Risk map for 2024-07-21 (87 fires that day, 86 caught, 1 missed). ECCC enquiry for real lightning-strike data sent. |
| 19 Nov 2026 | **D1 presentation done**, class 12:00–15:00, went well. Final deck v2-14 (23 slides, speaker notes removed). |
| 20–21 Nov 2026 | **Phase 1 analysis closed:** which 2024 fires were missed (spring problem, North-Coastal weakest), calibration (scores are rankings, not probabilities), and missed fires by cause (74 lightning / 35 human, the misses follow the mix of fires, not one cause). Nothing left in the analysis except writing it up. |
| 25 Nov 2026 | **D2 decision brief written:** push first (required for marks), then XGBoost if wanted, then the report. The decision is still open. |
| 1 Dec 2026 | **ECCC lightning reply: none by the 1 Dec drop date, so the real-strike filter is dropped** and the report will say so. ERA5 storm proxies are already in the model. **GitHub push still not done**, the public repo only has work through ~13 Nov; everything since is only on the local machine and in the workspace. **D2 report not yet started.** |

---

## 1. The research question

**Using the daily weather information available for an area, the Fire Weather Index (FWI) system codes, including the antecedent drought codes (DC, DMC), can we predict whether a wildfire is likely to occur in that area on a given day?**

In the form we settled on 9 Nov 2026:

> A map of BC divided into squares, predicting which squares are at risk tomorrow.

### 1.1 What we are predicting

- **Unit of analysis:** one **grid square × day**. Not one fire. Every square, every day, gets a row, including the many days where nothing happened.
- **Grid square:** 0.25° latitude × 0.25° longitude, about 25 km × 25 km. BC is divided into these squares; squares that are mostly ocean or outside BC are dropped in the audit.
- **Target:** `≥1 wildfire started in that square on that day` (yes / no). Binary classification.
- **Timing:** the primary task is **1-day-ahead** prediction. Weather up to today is used to predict a fire **tomorrow**. Using same-day weather to "predict" a fire that already started that day is not a prediction, it is describing the same day. Same-day association is a diagnostic only, not the main result.
- **Predictors:** daily FWI system codes for that square, FWI, FFMC, DMC, DC, ISI, BUI, on the day and lagged (1, 3, 7, 14 days before), plus season/month and the square's location (latitude, longitude), plus the ignition mechanisms added in Runs 6–7: roads and population for human fires, storm CAPE for lightning fires. Soil moisture was left for a later phase and was never used.

### 1.2 Why a square, not an exact point

A single exact latitude/longitude is too fine. Weather is not measured at every point, and a fire almost never starts at exactly the same coordinates twice, so the probability for one exact point on one day would be near zero, always. A square aggregates enough history for the model to learn from, while still giving a useful map.

### 1.3 Supporting questions

1. Which FWI codes, and which look-back window (1, 3, 7, 14 days), carry the most signal for next-day occurrence?
2. Does the model work equally well across BC, or does it miss fires in some regions (e.g. north vs south, coastal vs interior)?
3. How much faster / more memory-efficient is the PySpark pipeline than a single-machine Pandas baseline as the data grows?

### 1.4 Scope

- **Geography:** British Columbia.
- **Period:** fire seasons (April–October), **2015–2024**, confirmed workable by the audit on 9 Nov 2026, because ERA5-FWI-SN covers 1950–2025 (see Appendix B). We settled on this period as the starting point; teammate agreement still pending. Extend to 2000–2024 only if the first version works and time allows.
- **Stretch goal:** if BC works early, extend to Alberta / western Canada. Not a dependency.
- **Secondary / stretch analysis:** the in-class form's original escalation question, for fires that did start, did they exceed 200 ha, given the weather before the report date? Only after the occurrence pipeline is complete.

---

## 2. Datasets and sources

All links were verified live on 9 Nov 2026 unless noted otherwise. Record the exact URL, access date, file name, size, row count and date range for each dataset in the audit, do not quote counts from the in-class form as fact until you have counted them.

### 2.1 Primary datasets

| # | Dataset | What it is for | Source |
|---|---|---|---|
| 1 | **NFDB fire points**, Canadian National Fire Database, fire point data | The **labels**. One row per real fire, with latitude, longitude, report date (`REP_DATE`), size (`SIZE_HA`) and cause. A fire's lat/lon puts it into a grid square; its date marks that square-day as "fire". | CWFIS / Natural Resources Canada, https://cwfis.cfs.nrcan.gc.ca/downloads/nfdb/fire_pnt/current_version/, `NFDB_point_txt.zip` (24 MB) or `NFDB_point_shp.zip` (40 MB). Use the full point file, not the large-fires-only file. |
| 2 | **ERA5-FWI-SN gridded FWI**, daily gridded Canadian FWI System indices from ERA5 reanalysis | The **main weather input**. Daily FFMC, DMC, DC, ISI, BUI, FWI and DSR for every 0.25° grid square, every day. This is what gives every square its weather, even where there are no weather stations. | UQAM ESCER, via Borealis Dataverse, DOI 10.5683/SP3/4B18XZ, Canada-only NetCDF, one file per variable per year, ~25 MB/file; 70 files ≈ 1.7 GB for 2015–2024. Verified 9 Nov 2026 by opening the 2023 FWI file (see Appendix B). **Do not use the Zenodo NRCan dataset (record 3626193), its files end in 2018.** |
| 3 | **ERA5 storm data (CAPE + convective rain)**, added 14–15 Nov 2026 | **Lightning-ignition evidence.** Daily max CAPE and convective rain, with 7- and 14-day lookbacks. 20 files, Mar–Oct 2015–2024, hourly → daily. | Copernicus / ECMWF, https://cds.climate.copernicus.eu/ (dataset `reanalysis-era5-single-levels`) |
| 4 | **BC Digital Road Atlas + WorldPop 2020**, added 13–14 Nov 2026 | **Human-ignition evidence.** Distance to the nearest road, road length per square, people per square. | BC Data Catalogue (Road Atlas, File Geodatabase, 1,080,540 segments) and WorldPop (GeoTIFF, ~100 m). |
| 5 | **ERA5 weather and soil moisture**, Copernicus Climate Data Store | **Not used.** Temperature, humidity, wind, precipitation and soil moisture, per square per day. Most of it is already inside the FWI codes; soil moisture was left for a later phase. | Copernicus / ECMWF, https://cds.climate.copernicus.eu/ |

### 2.2 Checking and cross-check datasets

| # | Dataset | What it is for | Source |
|---|---|---|---|
| 6 | **CWFIS FWI station observations** (`fwi_obs`) | **Validation.** Real station measurements of the FWI system (tens of millions of station-days; e.g. the 2010s file is 806 MB). Use to check the gridded FWI data against reality, not as the main input for the map. | CWFIS / Natural Resources Canada, https://cwfis.cfs.nrcan.gc.ca/downloads/fwi_obs/, decade files, e.g. `cwfis_fwi2010s.csv`, `cwfis_fwi2020s.csv.bz2`. Station list: `cwfis_allstn2025.csv`. |
| 7 | **BC Wildfire Fire Incident Locations, Historical** | **Cross-check.** BC-only incident points, plus fire centre / fire zone boundaries for drawing the map. Note: it mixes real fires with suspected fires, nuisance fires and smoke chases, and its coordinates are EPSG:3005 (BC Albers), not lat/lon, reproject before use. | BC Data Catalogue, https://catalogue.data.gov.bc.ca/dataset/bc-wildfire-fire-incident-locations-historical |

### 2.3 Sources to avoid

- **Kaggle wildfire CSVs** (small US / global fire datasets): usually a few thousand rows, no FWI codes, no Canadian coverage. They would weaken the Big Data justification.
- **NASA FIRMS hotspots alone:** satellite detections, not confirmed fires with a report date. Audited 13 Nov 2026 and set aside for the main model, a detection only shows a fire already burning, so it cannot label a fire *starting* tomorrow. Good for a map, not for labelling square-days.

---

## 3. What "Big Data" means here

Do not claim all five Vs. Prove the ones that are true:

- **Volume:** the gridded FWI data covers every square in BC, every day, for years, millions of square-days. The station observations are tens of millions of rows / hundreds of MB per decade file. The modelling table itself is large, unlike a fire-centre version (which would be only about 55,000 region-days).
- **Variety:** NetCDF grids + tab-delimited text + compressed CSV (.bz2) + shapefile / KML + File Geodatabase + GeoTIFF + GeoJSON. Different schemas, different coordinate systems (BC Albers vs lat/lon), different date formats.
- **Veracity:** missing station readings, delayed `REP_DATE`s, fires with 0.0 lat/lon or plotting outside Canada, ambiguous dates, grid cells with no land. The audit must quantify these.
- **Velocity:** honest answer is *low*, this project uses historical archives, not a live stream. Say that plainly in the report.
- **Value:** a daily risk map helps fire centres prepare crews and equipment for tomorrow, but only if the model is honest about where it misses fires.

### 3.1 The Big Data experiment (required by the course)

Compare **the same** preparation + aggregation workload in PySpark vs single-machine Pandas, at **25%, 50% and 100%** of the audited records. Same machine, same input, same operations, repeated runs. Measure execution time, peak memory and scaling efficiency. Hypothesis only (not a conclusion in advance): Spark may be slower on the smallest slice and faster as data grows. This experiment, not the model accuracy, is what makes the project a Big Data project.

**Result (16 Nov 2026):** the hypothesis was wrong in the interesting way, Pandas was faster at every size (4.0× at 25%, 2.7× at 50%, 1.9× at 100%). Spark's fixed overhead barely grows with data; Pandas is faster while the data fits in memory. The honest report line: at 3.2M rows on one machine, Spark was not the fastest engine, its value here is handling data that does not fit in memory and scaling across machines, not speed at this size.

---

## 4. Pipeline

```
ERA5 gridded FWI (BC squares, daily)      NFDB fire points (BC, report dates)
        │                                            │
        ▼                                            ▼
  Ingest (Spark reads NetCDF,               Ingest (Spark reads .txt,
  partitioned by year)                       no full decompress needed)
        │                                            │
        ▼                                            ▼
  Clean: check grid coverage,               Clean: drop 0.0 coords,
  parse dates, flag missing cells           outside-BC, missing REP_DATE,
                                            dedupe
        │                                            │
        ▼                                            ▼
  Build lag features per square-day:        Assign each fire to its
  FWI / FFMC / DMC / DC / ISI / BUI        grid square + report date
  today + 1 / 3 / 7 / 14-day means
        │                                            │
        └──────────────┬─────────────────────────────┘
                       ▼
        Build the square-day panel:
        every BC land square × every day
        (fire season, Apr–Oct)
        label = ≥1 fire started in that
        square the NEXT day (1-day-ahead)
        features = FWI codes today + lags,
        month, lat, lon
                       │
                       ▼
        Train / validation / test, TIME-ordered
        (train ≤2021, validate 2022–23, test 2024)
       , never shuffle randomly, never use
        weather after the prediction day (leakage)
                       │
                       ▼
        Models (PySpark MLlib): logistic regression
        (baseline, interpretable) → decision tree →
        random forest. Baseline: always predict "no fire".
                       │
                       ▼
        Evaluate: precision, recall, F1, PR-AUC,
        confusion matrix, false-negative rate
        by region + by year. Calibration check.
        Map: predicted risk per square for
        example high-risk days.
                       │
                       ▼
        Scaling experiment (Spark vs Pandas)
        + visualisations + final report / slides
```

What the diagram leaves out: after the panel, two mechanism feature groups were added, human features from roads and population (Run 6) and storm features from ERA5 CAPE (Run 7), and the cause split (Run 5) trains one model set per cause and combines the alarms. The final panel is `panel_causes_lags_2015-2024.parquet` (26 features).

### 4.1 Key technical decisions (write these down in the audit)

- **Grid:** 0.25° squares. Confirm the exact number of BC land squares in the audit.
- **Period:** fire season April–October, starting 2015–2024. Winter days add mostly "no fire" rows and little signal.
- **Lag features:** DC and DMC build up over weeks, so include 7- and 14-day means, not just day-0 values. For the 1-day-ahead task, all features must come from day t or earlier to predict day t+1.
- **Class imbalance:** most square-days have no fire (well over 99%). Use class weights, and judge by recall on fire days and PR-AUC, never by overall accuracy alone.
- **Leakage rule:** no weather from after the prediction day, no same-day fire information in the features, no future days in training.
- **Reproducibility:** one repo, fixed Spark/Python versions, random seeds, a README with exact download URLs + dates, and scripts that re-run from raw downloads to the panel.

---

## 5. Models and evaluation

| Model | Role | Why |
|---|---|---|
| Always predict "no fire" | Baseline | Tells you what accuracy-without-skill looks like; any model must beat it on recall for fire days, not just accuracy. |
| Logistic regression (regularised, PySpark MLlib) | Interpretable baseline | Coefficients show which FWI codes matter; easy to explain in the presentation. |
| Decision tree | Interpretable non-linear model | Shows thresholds (e.g. FWI above X + DC above Y). |
| Random forest | Main candidate | Usually strongest on tabular data; feature importance for the discussion. |
| XGBoost (plain Python) | Gradient boosting, tested on validation | Published work (including ECMWF's operational SPARKY system) found it beats random forest on tabular data. Not in Spark MLlib, so it runs in plain Python. |

**Metrics:** precision, recall (especially recall on fire days, a missed fire day is the costly error), F1, PR-AUC, confusion matrix, calibration.

**By-group:** false-negative rate by region (north / south / coastal / interior) and by year, to answer the fairness question, is the model less reliable in some parts of BC?

**If the model is weak, that is still a result.** A documented, fairly evaluated model with honest regional failure analysis scores better than an inflated accuracy number. Do not tune the threshold on the test set.

**Final model (agreed 15 Nov 2026):** the union random forest, two specialists (lightning + human), alarm if either fires. 2024 test: recall 0.912, precision 0.010. Global random forest reported alongside (recall 0.891, PR-AUC 0.029, ROC-AUC 0.912).

---

## 6. Literature

Deliverable 1 requires ≥8 relevant sources, ≥5 peer-reviewed, IEEE style, preferably recent. Three solid ones so far:

1. P. Jain et al., "Drivers and impacts of the record-breaking 2023 wildfire season in Canada," *Nature Communications*, vol. 15, 2024.
2. C. C. Hanes et al., "Fire-regime changes in Canada over the last half century," *Canadian Journal of Forest Research*, vol. 49, no. 3, 2019.
3. C. Benoit, J. Durand, P. Gachon, J. Boucher, and Y. Boulanger, "A daily gridded dataset of the Fire Weather Index across Canada, with calculations based on the sun's elevation," *Earth System Science Data*, vol. 18, pp. 5995–6015, 2026, doi: 10.5194/essd-18-5995-2026. This is the peer-reviewed paper describing ERA5-FWI-SN, the main weather source for the model (dataset 2 in §2.1). The authors compared their gridded FWI against CWFIS station FWI for 1 May–30 Sep, 2015–2024, for all available stations, the same window and the same station check planned for Step 1, so the BC-only check can be compared against their Canada-wide comparison. No validation figure from the paper is quoted here; check its comparison table before citing one.

**Still to write (1 Dec 2026):** the full literature review and the IEEE reference list. Five more sources are banked from the research done 13 Nov 2026 (Xu et al. BCWildfire 2025, Di Giuseppe et al. ECMWF SPARKY 2025, Woolford et al. Ontario FOP 2021, Phelps & Woolford Alberta 2021, plus Coogan et al. 2022 and Porta et al. CanadaFireSat), they need to be read properly and written up, not just listed.

**Search plan (do this in Step 1, together):** Google Scholar / FDU library, "wildfire prediction FWI machine learning Canada", "grid cell wildfire occurrence prediction", "ERA5 FWI wildfire", "random forest fire occurrence", "Spark wildfire big data". For each paper record: dataset, method, framework, findings, limitations, then write the comparison table the course requires. Do not cite a paper you have not at least read the abstract + methods of.

---

## 7. Timeline. 9 Nov to 10 Dec (what actually happened)

| When | What | Who (proposed) | Outcome |
|---|---|---|---|
| **9–12 Nov** | **Step 1. Data audit.** Download ERA5 gridded FWI + NFDB point file. Count squares, rows and fires, check fields, check BC coverage, check missingness. Confirm grid, period and scope in writing. Set up repo + Spark environment and prove it runs. | Both together (this is the learning step, do not split it) | Done 10 Nov. Audit note + Spark proof (494,049 rows). |
| **13–18 Nov** | **Step 2. Cleaning + panel.** Grid assignment, FWI cleaning, lag features, square-day panel with 1-day-ahead labels, saved as Parquet. | One member: data preparation + documentation | Done 11 Nov. Panel: 4,672,823 rows. |
| **19–25 Nov** | **Step 3. Modelling.** Baseline + logistic regression + decision tree + random forest in PySpark MLlib, time-ordered splits. | The other member: modelling + benchmarking | Done 16 Nov, nine runs, not four. Cause split, human features, storm features and XGBoost all ran in this window. 2024 test done 15 Nov. |
| **26 Nov–2 Dec** | **Step 4. Evaluation + scaling experiment.** Final test evaluation, by-region false negatives, calibration, risk maps for example days, Spark vs Pandas at 25/50/100%. | Both: evaluation + writing | Mostly done early (16 Nov scaling + risk map; 20–21 Nov Phase 1). The GitHub push, planned here, is still not done as of 1 Dec. |
| **1–9 Dec** | **Step 5. Report + demo.** Final report (Deliverable 2), charts, pipeline diagram, risk maps, limitations + ethics section. | Both: writing + presentation | Not started as of 1 Dec. Report draft aimed for 6 Dec; 7–8 Dec is buffer. |
| **9 Dec** | Final submission (safe date; D2 brief says 10 Dec 9pm) |, | Not yet submitted. |
| **10 Dec** | Presentation / viva-demo | Both | Not yet presented. |

### 7.1 Risks and mitigations

1. **Gridded FWI files are bigger / messier than expected** → start with 2015–2024, fire season only; extend backwards only if time allows. The audit decides this, not optimism.
2. **Station coverage is uneven / gridded data has gaps in the north** → report coverage per region; cross-check gridded FWI against station observations (Dataset 6).
3. **Spark setup eats a week** → prove Spark reads one file in Step 1. If local Spark will not run, use Databricks Community Edition / Google Colab with PySpark as a documented fallback, decide by 12 Nov, not 25 Nov. (Resolved: local Spark ran fine.)
4. **One partner goes quiet / uneven work** → both must be able to explain the whole pipeline in the presentation; keep a shared task log from day one.
5. **Model performs poorly** → report it honestly with the by-region analysis; a weak-but-honest model with a good scaling experiment is a passable project, a faked strong one is not.

---

## 8. Division of labour

- **Data preparation and documentation:** audit, cleaning rules, grid assignment, data-quality log.
- **Modelling and benchmarking:** MLlib models, evaluation, Spark vs Pandas experiment.
- **Both:** evaluation, writing, presentation, and both must understand the whole pipeline end to end.

**Working method for learning:** do Step 1 together, in the open, one notebook at a time. Explain the idea in plain English first, then build it, run it, and check the result together. No background scripts running unseen.

**Note (1 Dec 2026):** the task breakdown for D2 still needs to be written with real contributions, including the data-preparation half, marks are distributed on individual efforts, so this cannot be left to the last day.

---

## 9. Decisions

1. **Period / source, resolved by the audit, teammate agreement pending:** 2015–2024, fire season April–October, ERA5-FWI-SN (see Appendix B). The grid version was agreed; teammate confirmation is still outstanding.
2. **Environment, resolved 10 Nov 2026:** local PySpark on the local machine. Spark proof passed there (494,049 rows), so the Databricks/Colab fallback is not needed.
3. **Repo, resolved 10 Nov 2026:** public GitHub repo https://github.com/Yatish84/BC_WildFire.git, in sync (3 commits as of 10 Nov). Data stays git-ignored on the local machine. **As of 1 Dec the repo is behind: only work through ~13 Nov is pushed; the push is still to do.**
4. **Phase 2 variables, resolved 15 Nov 2026:** storm features (CAPE + convective rain) were built and used; soil moisture was not. The model is FWI + lags + location + human features + storm features (26 features).
5. **Final model, resolved 15 Nov 2026:** union random forest (recall 0.912 on 2024), global random forest alongside.
6. **XGBoost on 2024, open:** script ready, not yet copied to the local machine or run. If tested, both 2024 numbers must be reported side by side.
7. **ECCC lightning data, closed 1 Dec 2026:** enquiry sent 16 Nov, no reply by the 1 Dec drop date, so the real-strike filter is dropped and the report says so.

---

---

## Appendix A. NFDB audit (9 Nov 2026, checked from the real file)

- **File downloaded:** `NFDB_point_txt.zip` (24 MB) from https://cwfis.cfs.nrcan.gc.ca/downloads/nfdb/fire_pnt/current_version/
- **File inside:** `NFDB_point_20260811.txt`, 79.4 MB, **448,618 fires** (plus header), years 1930–2025, plus 95 rows with year −999 (unknown).
- **BC:** 156,570 fires in total; **15,308 in 2015–2024**, of which 14,980 in Apr–Oct. By year 2015–2024: 1,863 / 1,068 / 1,349 / 2,089 / 834 / 668 / 1,649 / 1,783 / 2,280 / 1,725. Causes in BC 2015–2024: Natural/lightning 9,697, Human 5,322, Unknown 289. Fires over 200 ha in BC 2015–2024: 849. No BC 2015–2024 rows have 0.0 lat/lon or a missing `REP_DATE`.
- **Columns (24):** see the table in the chat reply of 9 Nov 2026. The columns we actually use for the grid model are `LATITUDE`, `LONGITUDE`, `REP_DATE` (to label the square-day), plus `SRC_AGENCY` (filter to BC), `SIZE_HA` and `CAUSE` (descriptive / stretch analysis only). Columns that are mostly empty in the full file, `ATTK_DATE` (99.8% missing), `NAT_PARK` (99.0%), `PRESCRIBED` (99.6%), `CFS_NOTE2` (99.8%), `RESPONSE` (85.0%), `FIRENAME` (84.6%), `PROTZONE` (81.8%), are not used.

*Sources checked 9 Nov 2026: CWFIS NFDB download index and FWI observation index (live directory listings), CWFIS data-services how-to, BC Data Catalogue incident-locations page, Zenodo ERA5 FWI record 3626193. Record counts in the in-class form (400k+ fires, 50M+ weather records, 1980–2020) are treated as claims to verify in the audit, not as facts.*

## Appendix B. ERA5 gridded FWI audit (9 Nov 2026, resolved: ERA5-FWI-SN chosen)

**Decision resolved 9 Nov 2026: use ERA5-FWI-SN for 2015–2024. Do not use the Zenodo dataset.**

- **Zenodo index record:** https://zenodo.org/records/3626193 (published 23 Jan 2020, v1.0). It holds only metadata + a download script, the actual data live in 14 separate sub-records, one per variable (FFMC, DMC, DC, ISI, BUI, FWI, DSR) × two DC start-up methods (default DC=15, and overwintered DC).
- **Coverage, why Zenodo was rejected:** the overwintered FWI record (https://zenodo.org/records/3539654, DOI 10.5281/zenodo.3539654) runs **1979–2018 only**, 40 annual files, 17.7 GB in total for FWI alone. There is no 2019–2024 file. File sizes (overwintered FWI, global, per year): 2015: 455.9 MB; 2016: 461.6 MB; 2017: 457.9 MB; 2018: 437.9 MB.
- **ERA5-FWI-SN (chosen):** DOI 10.5683/SP3/4B18XZ, UQAM ESCER, Canada-only, 1950–2025, 0.25° (~31 km), solar-noon method, NetCDF + GeoTIFF, one file per variable per year, about 25 MB per file. Variables: FFMC, DMC, DC, ISI, BUI, FWI, DSR, plus small files DSRc, FSL, Onset, WinterOnset. For 2015–2024, the seven main variables are 70 files, about 1.7 GB.
- **Verified by opening a real file, 9 Nov 2026:** `Risque-ESCER_ERA5_FWI_daily_2023_Can_0p25grid.nc` (25 MB, file id 965043). Dimensions: `time` 365 days (1 Jan–31 Dec 2023), `lat` 166 values (83.0° down to 41.75°), `lon` 354 values (−141.0° to −52.75°), one data variable `FWI`, WGS84 / EPSG:4326, 0.25°. BC box (lat 48–60°, lon −139° to −114°): 4,949 cells, 2,925 non-missing on 18 Aug 2023; Kelowna cell FWI 25.3 on 18 Aug 2023, NaN on 15 Jan 2023 (FWI is not calculated outside the fire season). BC box, all of 2023: 501,266 non-missing values out of 1,806,385 cell-days.
- **Panel size estimate (updated):** about 2,900 BC land squares × 214 fire-season days × 10 years ≈ 6.2M square-days before dropping missing values. Still a real Big Data panel.
- **Alternative not chosen:** CEMS Fire Danger Indices (Copernicus, DOI 10.24381/cds.0e89c522, daily, 0.25°, global, 1940–present), also covers 2019–2024, but needs a free CDS account + API, unlike the open ERA5-FWI-SN download.
