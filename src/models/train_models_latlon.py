"""
Step 3 — Modelling (latitude/longitude experiment): same models,
same splits, same lag features as train_models_lags.py, PLUS the
square's latitude and longitude as features. Exploration Step 4.2
showed the same FWI means different things in different regions
(North-Interior: highest mean FWI, 0.082% fire rate; South-Interior:
0.512%), and the first two runs missed half the fires in
North-Coastal but only a fifth in South-Interior. If giving the
model "where" helps, PR-AUC should rise and the North-Coastal miss
rate should fall. Compare with reports/model_validation_lags.csv.
Note: latitude/longitude are the square's position, known before
the fire -- not leakage. The model is still predicting tomorrow
from information available today.

What this script does (and why), in the order it does it
--------------------------------------------------------
1. Loads the panel (data/processed/panel_2015-2024.parquet) in PySpark.
2. Splits it BY YEAR, never randomly:
     train    = 2015-2021   (about 3.3 million rows)
     validate = 2022-2023   (about 0.95 million rows)
     test     = 2024         (about 0.49 million rows) -- NOT TOUCHED here.
   Why time-ordered? A random split would mix future years into training,
   so the model would be cheating by seeing the future. The test set stays
   aside until we have picked a winner on validation; a second script
   (evaluate_test.py, Step 4) will run the winner on it exactly once.
3. Trains four things on the training years, all on the same seven FWI
   codes (FFMC, DMC, DC, ISI, BUI, FWI, DSR):
     a. Baseline: always predict "no fire". It scores 99.76% accuracy and
        catches 0 fires. Every real model has to beat THAT.
     b. Logistic regression: the smooth-climb model. Exploration showed the
        fire rate climbs smoothly with FWI (no sudden jump), which is the
        pattern this model is built for. It is also the most explainable:
        each code gets a weight you can read.
     c. Decision tree: the threshold model ("if FWI > 20 and DMC > 40,
        risk is high"). Explainable, but jumpy -- small data changes move
        its thresholds.
     d. Random forest: many trees voting together. It can capture
        combinations ("high FWI in the south") the other two cannot, and
        it is steadier than a single tree. The price is that you cannot
        read a simple rule out of it.
4. Compares them on the VALIDATION years only, by:
     - PR-AUC (area under the precision-recall curve): the headline metric
       for a rare-yes problem. It measures how well the model RANKS fire
       days above non-fire days, across every possible threshold, before
       we commit to one. Higher is better; the always-no-fire baseline
       scores about 0.002 (the base rate) -- effectively nothing.
     - ROC-AUC: the same idea for the true-positive/false-positive curve.
     - Recall, precision and F1 at the model's best threshold: the
       threshold (the probability above which we say "fire") is chosen
       on the VALIDATION set by scanning thresholds and picking the one
       with the best F1. It is never picked on the test set. Note the
       usual default of 0.5 would be useless here: even the riskiest
       squares only have a ~1% fire rate, so almost nothing scores
       above 0.5.
   Accuracy is printed for completeness but is NEVER the headline: the
   baseline already "wins" it at 99.76% while catching no fires.
5. Breaks the false negatives down by region for each model (North/South
   at latitude 55, Coastal/Interior at longitude -125 -- the same split
   as exploration Step 4.2). Exploration showed South-Interior has 75.5%
   of all fires while North-Interior has the highest mean FWI but a
   0.082% fire rate, so a model that only works in the south is not
   actually good. We need to see that here.
6. Saves the comparison table to reports/model_validation.csv.

Two things the script does on purpose
--------------------------------------
- Class weights: fires are 1 in 413 rows. Without weights, every model
  learns to just say "no" to everything. So each fire row is weighted
  about 413x more than a non-fire row (the exact weights are computed
  from the training set, so the two classes balance out). The same
  weights are used for all three models, so the comparison is fair.
- Scaling for logistic regression only: the codes live on different
  scales (FFMC 0-101, DSR 0-~20). Logistic regression needs them put on
  a common scale first (StandardScaler), or the big numbers dominate.
  Trees do not care about scale, so they use the raw codes.

What it does NOT do (deliberately, for version 1)
--------------------------------------------------
- No lag features (1/3/7/14-day means): the panel has only day-t codes.
  Train on that first, then test whether lags help on validation.
- No region feature: same reason -- test it after the baseline.
- No test-set evaluation: that comes in Step 4, once a winner is picked.

How to run (from the project root, in the .bcwild_venv environment)
-------------------------------------------------------------------
    python src/models/train_models.py

It prints the comparison table and saves it to reports/model_validation.csv.
Expect it to take several minutes -- the random forest trains 50 trees
on 3.3 million rows. Java 17 must be active (see README: JAVA_HOME).
"""

import argparse
from pathlib import Path

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    DecisionTreeClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lit, when

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "processed" / "panel_lags_2015-2024.parquet"
OUT = ROOT / "reports" / "model_validation_latlon.csv"

FEATURES = ["FFMC", "DMC", "DC", "ISI", "BUI", "FWI", "DSR",
            "FWI_mean_3d", "FWI_mean_7d", "FWI_mean_14d",
            "DMC_mean_7d", "DC_mean_7d", "latitude", "longitude"]
LABEL = "fire_next_day"


def region(lat: float, lon: float) -> str:
    """Same rough regions as exploration Step 4.2 (not official fire centres)."""
    ns = "North" if lat >= 55 else "South"
    ci = "Coastal" if lon < -125 else "Interior"
    return f"{ns}-{ci}"


def best_threshold(pdf: pd.DataFrame) -> dict:
    """Scan thresholds on validation probabilities, pick the best F1.

    pdf has columns: label (0/1), prob (model probability of fire).
    Returns the best threshold and recall/precision/F1/accuracy at it.
    """
    best = {"threshold": 0.0, "f1": -1.0}
    for t in [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5]:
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
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            }
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", default=str(PANEL), help="Panel Parquet path")
    parser.add_argument("--out", default=str(OUT), help="Metrics CSV path")
    args = parser.parse_args()

    spark = (
        SparkSession.builder.appName("BC_WildFire Step 3 modelling (latlon)")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    panel = spark.read.parquet(args.panel)
    panel = panel.withColumn("year", col("date").substr(1, 4).cast("int"))
    train = panel.filter(col("year") <= 2021).cache()
    valid = panel.filter(col("year").between(2022, 2023)).cache()
    n_train = train.count()
    n_valid = valid.count()
    n_pos = train.filter(col(LABEL) == 1).count()
    n_neg = n_train - n_pos
    print(f"Train 2015-2021: {n_train:,} rows, {n_pos:,} fires "
          f"({n_pos / n_train:.3%})")
    print(f"Validate 2022-2023: {n_valid:,} rows "
          f"(test 2024 is NOT touched by this script)")

    # Class weights so the rare fire rows count: balanced weights make the
    # total weight of fires equal the total weight of non-fires.
    w_pos = n_train / (2 * n_pos)
    w_neg = n_train / (2 * n_neg)
    print(f"Class weights: fire rows x{w_pos:.1f}, non-fire rows x{w_neg:.2f}")
    train = train.withColumn(
        "weight", when(col(LABEL) == 1, lit(w_pos)).otherwise(lit(w_neg))
    )

    assembler = VectorAssembler(inputCols=FEATURES, outputCol="features_raw")
    scaler = StandardScaler(
        inputCol="features_raw", outputCol="features", withMean=True, withStd=True
    )

    models = {
        # Logistic regression needs scaled features; trees use the raw ones.
        "logistic_regression": Pipeline(stages=[
            assembler, scaler,
            LogisticRegression(
                featuresCol="features", labelCol=LABEL, weightCol="weight",
                maxIter=100, regParam=0.01,
            ),
        ]),
        "decision_tree": Pipeline(stages=[
            assembler,
            DecisionTreeClassifier(
                featuresCol="features_raw", labelCol=LABEL, weightCol="weight",
                maxDepth=5, seed=42,
            ),
        ]),
        "random_forest": Pipeline(stages=[
            assembler,
            RandomForestClassifier(
                featuresCol="features_raw", labelCol=LABEL, weightCol="weight",
                numTrees=50, maxDepth=8, seed=42,
            ),
        ]),
    }

    pr_eval = BinaryClassificationEvaluator(
        labelCol=LABEL, rawPredictionCol="rawPrediction", metricName="areaUnderPR"
    )
    roc_eval = BinaryClassificationEvaluator(
        labelCol=LABEL, rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    )

    results = []
    # --- Baseline: always predict "no fire" ---------------------------
    n_valid_pos = valid.filter(col(LABEL) == 1).count()
    results.append({
        "model": "always_no_fire (baseline)",
        "pr_auc": round(n_valid_pos / n_valid, 3),
        "roc_auc": 0.5,
        "threshold": "-",
        "recall": 0.0, "precision": 0.0, "f1": 0.0,
        "accuracy": round(1 - n_valid_pos / n_valid, 4),
    })
    print("\nBaseline (always no fire): recall 0, accuracy "
          f"{1 - n_valid_pos / n_valid:.4f} -- catches no fires.")

    for name, pipeline in models.items():
        print(f"\nTraining {name} ...")
        model = pipeline.fit(train)
        pred = model.transform(valid)
        # Probability of class 1 is the second element of the vector.
        pdf = (
            pred.select(LABEL, "probability", "latitude", "longitude")
            .toPandas()
        )
        pdf["prob"] = pdf["probability"].apply(lambda v: float(v[1]))
        pdf = pdf.rename(columns={LABEL: "label"})
        pr_auc = pr_eval.evaluate(pred)
        roc_auc = roc_eval.evaluate(pred)
        bt = best_threshold(pdf[["label", "prob"]])
        print(f"  PR-AUC {pr_auc:.3f}  ROC-AUC {roc_auc:.3f}  "
              f"best threshold {bt['threshold']}: recall {bt['recall']}, "
              f"precision {bt['precision']}, F1 {bt['f1']}")
        results.append({
            "model": name,
            "pr_auc": round(pr_auc, 3),
            "roc_auc": round(roc_auc, 3),
            "threshold": bt["threshold"],
            "recall": bt["recall"], "precision": bt["precision"],
            "f1": bt["f1"], "accuracy": bt["accuracy"],
        })
        # False negatives by region at this model's best threshold.
        pdf["pred"] = (pdf["prob"] >= bt["threshold"]).astype(int)
        pdf["region"] = [
            region(la, lo) for la, lo in zip(pdf["latitude"], pdf["longitude"])
        ]
        fn_by_region = pdf[(pdf["label"] == 1) & (pdf["pred"] == 0)]
        print("  False negatives (missed fires) by region:")
        for reg, grp in pdf[pdf["label"] == 1].groupby("region"):
            missed = len(fn_by_region[fn_by_region["region"] == reg])
            print(f"    {reg}: {missed} missed of {len(grp)} fires "
                  f"({missed / len(grp):.1%} missed)")

    table = pd.DataFrame(results)
    print("\n=== Validation results (2022-2023) ===")
    print(table.to_string(index=False))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"\nSaved to {args.out}")
    print("Next: pick the winner on this table, then run it ONCE on 2024.")
    spark.stop()


if __name__ == "__main__":
    main()
