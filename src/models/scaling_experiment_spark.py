"""Step 4a — Scaling experiment, Spark side.
Big Data wildfire project (CSCI 6686).

In plain words, what this is:
  The course asks for proof that the Big Data tool earns its place:
  as the data grows, does Spark stay fast, or does it slow down
  just like a single machine? This script answers that for the
  Spark side. It trains the headline model — the random forest,
  50 trees, depth 8, seed 42 — on 25%, then 50%, then 100% of the
  training set, and times each run. It also scores each model on
  the full validation set (2022-2023), so we can see whether more
  data actually makes the model better, or whether it plateaus.

  The companion script, src/models/scaling_experiment_pandas.py,
  does the exact same thing with Pandas + scikit-learn on the same
  machine. The two CSVs together make the report's scaling table
  and chart: time against data size, Spark vs Pandas.

What stays the same across every run (the fair fight):
  - Same model: random forest, 50 trees, maxDepth 8, seed 42.
  - Same 26 features as the storm-features run (Run 7).
  - Same split: train 2015-2021, validate 2022-2023, test 2024
    is NOT touched — the scaling experiment never needs it.
  - Same class weights, recomputed on the training rows actually
    used at each fraction (fire rows x~234, non-fire x~0.50 at 100%).
  - Same machine: Spark runs on local[*], i.e. all cores, just as
    the Pandas script uses n_jobs=-1 (all cores). Both engines get
    the whole machine, so the comparison is engine vs engine,
    not cores vs cores.

What changes:
  - Only the fraction of the training set: 25% (~808k rows),
    50% (~1.6M rows), 100% (3,232,767 rows). The fractions are
    random samples with a fixed seed (42), so the experiment is
    repeatable. Note: Spark's random sample and Pandas' random
    sample use different random-number generators, so the two
    engines do NOT train on the identical rows at 25% and 50% —
    they train on the same-sized random sample of the same
    population. That is fine: the point is the size, not the
    identical rows.

What it measures, per fraction:
  - fit_seconds: wall-clock time to train the forest.
  - score_seconds: wall-clock time to score all 951,700
    validation square-days.
  - Validation PR-AUC, ROC-AUC, and recall/precision/F1 at the
    best-F1 threshold (same scan as the modelling runs, so the
    numbers are directly comparable with Run 7).

What it needs (all already built):
  - data/processed/panel_causes_lags_2015-2024.parquet
  - data/processed/human_features.parquet
  - data/processed/storm_features.parquet
  If any file is missing, the script stops with a clear message.

How to run (from the project root, in the .bcwild_venv environment)
-------------------------------------------------------------------
    python src/models/scaling_experiment_spark.py

Expect the three runs to take roughly 10-20 minutes in total
(the 100% run is the slow one). Java 17 must be active, and the
script raises Spark memory to 4 GB, as the storm-features build
needed after its out-of-memory crash.

Output:
  - reports/scaling_spark.csv — one row per fraction, with the
    timings and the validation metrics. The Pandas script writes
    reports/scaling_pandas.csv in the same format.
"""

import argparse
import time
from pathlib import Path

import pandas as pd
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lit, when

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "processed" / "panel_causes_lags_2015-2024.parquet"
HUMAN_FEATURES = ROOT / "data" / "processed" / "human_features.parquet"
STORM_FEATURES = ROOT / "data" / "processed" / "storm_features.parquet"
OUT = ROOT / "reports" / "scaling_spark.csv"

FEATURES = ["FFMC", "DMC", "DC", "ISI", "BUI", "FWI", "DSR",
            "FWI_mean_3d", "FWI_mean_7d", "FWI_mean_14d",
            "DMC_mean_7d", "DC_mean_7d", "latitude", "longitude",
            "dist_road_km", "road_km_in_square", "population", "pop_3x3",
            "cape_max_1d", "cape_max_7d", "cape_max_14d", "cp_mm_1d",
            "cp_sum_7d", "cp_sum_14d",
            "cape_days_above_500_14d", "cp_days_above_1mm_14d"]
LABEL = "fire_next_day"
FRACTIONS = [0.25, 0.5, 1.0]
SEED = 42
# Same threshold scan as the modelling runs.
THRESHOLDS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5]


def best_threshold(pdf: pd.DataFrame) -> dict:
    """Scan thresholds on validation probabilities, pick the best F1."""
    best = {"threshold": 0.0, "f1": -1.0}
    for t in THRESHOLDS:
        pred = (pdf["prob"] >= t).astype(int)
        tp = int(((pred == 1) & (pdf["label"] == 1)).sum())
        fp = int(((pred == 1) & (pdf["label"] == 0)).sum())
        fn = int(((pred == 0) & (pdf["label"] == 1)).sum())
        tn = int(((pred == 0) & (pdf["label"] == 0)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best["f1"]:
            best = {
                "threshold": t,
                "f1": round(f1, 3),
                "recall": round(recall, 3),
                "precision": round(precision, 3),
                "accuracy": round((tp + tn) / len(pdf), 4),
            }
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", default=str(PANEL))
    parser.add_argument("--features", default=str(HUMAN_FEATURES))
    parser.add_argument("--storm-features", default=str(STORM_FEATURES))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--fractions", default="0.25,0.5,1.0",
                        help="Comma-separated training fractions to run.")
    parser.add_argument("--driver-memory", default="4g",
                        help="Spark driver memory, e.g. 4g or 16g. The 4g "
                        "default is the setting from the storm-features "
                        "build (after its out-of-memory crash). Re-run with "
                        "16g to test whether the 4g cap, rather than Spark "
                        "overhead, explains the gap to Pandas — see the "
                        "scaling-experiment notes in the report.")
    args = parser.parse_args()
    fractions = [float(f) for f in args.fractions.split(",")]

    spark = (
        SparkSession.builder.appName("BC_WildFire Step 4 (scaling, Spark)")
        .config("spark.driver.memory", args.driver_memory)
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    panel = spark.read.parquet(args.panel)
    if LABEL not in panel.columns:
        raise SystemExit(f"Panel has no {LABEL} column -- expected {args.panel}")
    feats = spark.read.parquet(args.features)
    storm = spark.read.parquet(args.storm_features)
    panel = panel.join(feats, on=["latitude", "longitude"], how="left")
    if panel.filter(col("dist_road_km").isNull()).count():
        raise SystemExit("Panel rows found no human-feature row -- "
                         "re-run src/features/build_human_features.py.")
    panel = panel.join(storm, on=["date", "latitude", "longitude"], how="left")
    if panel.filter(col("cape_max_1d").isNull()).count():
        raise SystemExit("Panel rows found no storm-feature row -- "
                         "re-run src/features/build_storm_features.py.")
    print(f"Joined features onto the panel: {len(FEATURES)} features, "
          f"no missing squares.")

    panel = panel.withColumn("year", col("date").substr(1, 4).cast("int"))
    train_all = panel.filter(col("year") <= 2021).cache()
    valid_all = panel.filter(col("year").between(2022, 2023)).cache()
    n_train_full = train_all.count()
    n_valid = valid_all.count()
    print(f"Train 2015-2021: {n_train_full:,} rows; validate 2022-2023: "
          f"{n_valid:,} rows (test 2024 is NOT touched by this script)")

    assembler = VectorAssembler(inputCols=FEATURES, outputCol="features")
    pr_eval = BinaryClassificationEvaluator(
        labelCol=LABEL, rawPredictionCol="rawPrediction",
        metricName="areaUnderPR")
    roc_eval = BinaryClassificationEvaluator(
        labelCol=LABEL, rawPredictionCol="rawPrediction",
        metricName="areaUnderROC")

    rows = []
    for frac in fractions:
        if frac >= 1.0:
            train = train_all
        else:
            train = train_all.sample(withReplacement=False,
                                     fraction=frac, seed=SEED)
        n_train = train.count()
        n_pos = train.filter(col(LABEL) == 1).count()
        n_neg = n_train - n_pos
        w_pos = n_train / (2 * n_pos)
        w_neg = n_train / (2 * n_neg)
        train_w = train.withColumn(
            "weight", when(col(LABEL) == 1, lit(w_pos)).otherwise(lit(w_neg))
        )
        print(f"\n=== Fraction {frac}: train {n_train:,} rows, "
              f"{n_pos:,} fires; weights fire x{w_pos:.1f}, "
              f"non-fire x{w_neg:.2f} ===")
        rf = RandomForestClassifier(
            featuresCol="features", labelCol=LABEL, weightCol="weight",
            numTrees=50, maxDepth=8, seed=SEED)
        t0 = time.perf_counter()
        model = rf.fit(assembler.transform(train_w))
        fit_seconds = time.perf_counter() - t0
        print(f"  Fit took {fit_seconds:.1f} seconds")
        t0 = time.perf_counter()
        pred = model.transform(assembler.transform(valid_all))
        pdf = pred.select(LABEL, "probability").toPandas()
        score_seconds = time.perf_counter() - t0
        print(f"  Scoring validation took {score_seconds:.1f} seconds")
        pdf["prob"] = pdf["probability"].apply(lambda v: float(v[1]))
        pdf = pdf.rename(columns={LABEL: "label"})
        pr_auc = pr_eval.evaluate(pred)
        roc_auc = roc_eval.evaluate(pred)
        bt = best_threshold(pdf[["label", "prob"]])
        print(f"  PR-AUC {pr_auc:.3f}  ROC-AUC {roc_auc:.3f}  "
              f"best threshold {bt['threshold']}: recall {bt['recall']}, "
              f"precision {bt['precision']}, F1 {bt['f1']}")
        rows.append({
            "engine": "spark", "model": "random_forest",
            "fraction": frac, "train_rows": n_train,
            "train_fires": n_pos, "valid_rows": n_valid,
            "fit_seconds": round(fit_seconds, 1),
            "score_seconds": round(score_seconds, 1),
            "total_seconds": round(fit_seconds + score_seconds, 1),
            "pr_auc": round(pr_auc, 3), "roc_auc": round(roc_auc, 3),
            "threshold": bt["threshold"], "recall": bt["recall"],
            "precision": bt["precision"], "f1": bt["f1"],
            "accuracy": bt["accuracy"],
        })

    table = pd.DataFrame(rows)
    print("\n=== Scaling results, Spark ===")
    print(table.to_string(index=False))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"\nSaved {args.out}")
    print("Run src/models/scaling_experiment_pandas.py for the other half, "
          "then compare the two CSVs: time against data size, Spark vs Pandas.")
    spark.stop()


if __name__ == "__main__":
    main()
