"""
Save per-square 2024 predictions from the union random forest, so alarms
can be grouped by BC Wildfire Service fire centre.
Big Data wildfire project (CSCI 6686).

In plain words, what this is and why it exists:
  The once-only 2024 test (src/models/train_models_test2024.py) saved
  only summary numbers — recall, precision, F1. It did NOT save which
  squares were alarmed on which days, so the alarms cannot be split
  by region or by fire centre from those CSVs. This script re-runs
  THE SAME test models — the lightning random forest and the human
  random forest, same 26 features, same training years (2015-2023),
  same settings, same fixed 0.5 thresholds — and saves one row per
  2024 square-day with the two probabilities and the union alarm.

  This is NOT a new test and NOT a re-test. The models, data and
  thresholds are identical to the test run, so the headline numbers
  must come out the same (union recall 0.912, precision 0.010). The
  script checks that and prints a warning if they do not match. The
  only new thing is the per-square predictions file, which the test
  script did not save.

What it needs (all already built):
  - data/processed/panel_causes_lags_2015-2024.parquet
  - data/processed/human_features.parquet
  - data/processed/storm_features.parquet

How to run (from the project root, in the .bcwild_venv environment)
-------------------------------------------------------------------
    python src/models/predict_2024_union.py

Java 17 must be active. It trains 2 models (not 9), so it is much
quicker than the full test run.

Output:
  - data/processed/predictions_2024_union.parquet
    columns: date, latitude, longitude,
             prob_lightning, prob_human,
             alarm_union (1 if either probability >= 0.5, else 0),
             fire_next_day (the true label, for checking)
    One row per 2024 square-day (488,356 rows expected).

Next step (done off the Mac): group the alarms by BC Wildfire Service
fire centre (6 centres) using the fire-centre boundary polygons, and
count alarms per centre per day over the 214 fire-season days.
"""

import argparse
from pathlib import Path

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lit, when

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "processed" / "panel_causes_lags_2015-2024.parquet"
HUMAN_FEATURES = ROOT / "data" / "processed" / "human_features.parquet"
STORM_FEATURES = ROOT / "data" / "processed" / "storm_features.parquet"
OUT = ROOT / "data" / "processed" / "predictions_2024_union.parquet"

# The same 26 features as the storm-features run and the 2024 test.
FEATURES = ["FFMC", "DMC", "DC", "ISI", "BUI", "FWI", "DSR",
            "FWI_mean_3d", "FWI_mean_7d", "FWI_mean_14d",
            "DMC_mean_7d", "DC_mean_7d", "latitude", "longitude",
            "dist_road_km", "road_km_in_square", "population", "pop_3x3",
            "cape_max_1d", "cape_max_7d", "cape_max_14d", "cp_mm_1d",
            "cp_sum_7d", "cp_sum_14d",
            "cape_days_above_500_14d", "cp_days_above_1mm_14d"]
ANY_FIRE = "fire_next_day"
CAUSES = {
    "lightning": "fire_next_day_lightning",
    "human": "fire_next_day_human",
}
# Fixed thresholds from validation (same as the 2024 test).
THRESHOLD = 0.5
# Expected headline numbers from the once-only test run, for the check.
EXPECTED_RECALL = 0.912
EXPECTED_PRECISION = 0.010


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", default=str(PANEL), help="Cause-labelled panel path")
    parser.add_argument("--features", default=str(HUMAN_FEATURES),
                        help="Per-square human features parquet")
    parser.add_argument("--storm-features", default=str(STORM_FEATURES),
                        help="Per-square-day storm features parquet")
    parser.add_argument("--out", default=str(OUT), help="Predictions parquet path")
    args = parser.parse_args()

    spark = (
        SparkSession.builder.appName("BC_WildFire predict 2024 union")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    panel = spark.read.parquet(args.panel)
    for needed in list(CAUSES.values()) + [ANY_FIRE]:
        if needed not in panel.columns:
            raise SystemExit(f"Panel has no {needed} column.")
    feats = spark.read.parquet(args.features)
    storm = spark.read.parquet(args.storm_features)
    panel = panel.join(feats, on=["latitude", "longitude"], how="left")
    if panel.filter(col("dist_road_km").isNull()).count():
        raise SystemExit("Some panel rows found no human-feature row.")
    panel = panel.join(storm, on=["date", "latitude", "longitude"], how="left")
    if panel.filter(col("cape_max_1d").isNull()).count():
        raise SystemExit("Some panel rows found no storm-feature row.")
    print(f"Joined features onto the panel: {len(FEATURES)} features.")

    panel = panel.withColumn("year", col("date").substr(1, 4).cast("int"))
    train_all = panel.filter(col("year") <= 2023).cache()
    test_all = panel.filter(col("year") == 2024).cache()
    print(f"Train 2015-2023: {train_all.count():,} rows; "
          f"TEST 2024: {test_all.count():,} rows")

    assembler = VectorAssembler(inputCols=FEATURES, outputCol="features_raw")
    probs = {}
    for cause, label in CAUSES.items():
        n_train = train_all.count()
        n_pos = train_all.filter(col(label) == 1).count()
        w_pos = n_train / (2 * n_pos)
        w_neg = n_train / (2 * (n_train - n_pos))
        train_w = train_all.withColumn(
            "weight", when(col(label) == 1, lit(w_pos)).otherwise(lit(w_neg))
        )
        print(f"Training {cause} random forest "
              f"({n_pos:,} fires, weight x{w_pos:.1f}) ...")
        model = Pipeline(stages=[
            assembler,
            RandomForestClassifier(
                featuresCol="features_raw", labelCol=label, weightCol="weight",
                numTrees=50, maxDepth=8, seed=42,
            ),
        ]).fit(train_w)
        pred = model.transform(test_all)
        pdf = pred.select(
            "date", "latitude", "longitude", ANY_FIRE, "probability"
        ).toPandas()
        pdf[f"prob_{cause}"] = pdf["probability"].apply(lambda v: float(v[1]))
        probs[cause] = pdf[["date", "latitude", "longitude", ANY_FIRE,
                            f"prob_{cause}"]]
        print(f"  {cause}: scored {len(pdf):,} square-days")

    both = probs["lightning"].merge(
        probs["human"],
        on=["date", "latitude", "longitude", ANY_FIRE],
        how="inner",
    )
    both["alarm_union"] = (
        (both["prob_lightning"] >= THRESHOLD)
        | (both["prob_human"] >= THRESHOLD)
    ).astype(int)
    both = both.rename(columns={ANY_FIRE: "fire_next_day"})

    # Sanity check: the headline numbers must match the once-only test.
    tp = int(((both["alarm_union"] == 1) & (both["fire_next_day"] == 1)).sum())
    fp = int(((both["alarm_union"] == 1) & (both["fire_next_day"] == 0)).sum())
    fn = int(((both["alarm_union"] == 0) & (both["fire_next_day"] == 1)).sum())
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    n_alarms = tp + fp
    n_days = both["date"].nunique()
    print(f"\nUnion check on 2024: recall {recall:.3f} (expected "
          f"{EXPECTED_RECALL}), precision {precision:.3f} (expected "
          f"{EXPECTED_PRECISION}), alarms {n_alarms:,}, "
          f"days {n_days}, alarms/day {n_alarms / n_days:.1f}")
    if abs(recall - EXPECTED_RECALL) > 0.002 or \
            abs(precision - EXPECTED_PRECISION) > 0.002:
        print("WARNING: numbers do NOT match the once-only test run — "
              "something changed (features, settings or data). Do not "
              "use these predictions for the fire-centre split until "
              "this is explained.")
    else:
        print("Numbers match the once-only test run. Predictions are "
              "the same run, just saved per square.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    both[["date", "latitude", "longitude", "prob_lightning", "prob_human",
          "alarm_union", "fire_next_day"]].to_parquet(args.out, index=False)
    print(f"\nSaved {len(both):,} rows to {args.out}")
    print("Send this file to Muse for the fire-centre grouping.")
    spark.stop()


if __name__ == "__main__":
    main()
