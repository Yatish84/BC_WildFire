"""
Step 3c — One model per region: does splitting by region fix the north?

Big Data wildfire project (CSCI 6686).

In plain words, the idea and why it might work:
  The global lat/lon model (train_models_latlon.py) was the best so far
  overall (random forest PR-AUC 0.022, ROC-AUC 0.858), but it learned
  "south = fire" as a shortcut: it missed 72% of fires in North-Coastal
  and 61% in North-Interior, while missing only 11% in South-Interior.
  That happens because one model with one threshold has to serve four
  very different places at once. The fire rate in South-Interior is
  0.512% but only 0.062% in North-Coastal (exploration Step 4.2), so a
  threshold that is sensible in the south is far too strict in the north.

  This script trains the SAME three models separately in each of the
  four regions (North/South at latitude 55, Coastal/Interior at
  longitude -125 -- the same split as exploration Step 4.2). Each
  region's model gets:
    - its own class weights, computed from ITS OWN training fire rate
      (a North-Coastal fire row counts far more than a South-Interior
      one, because fires are rarer there), and
    - its own best-F1 threshold, picked on ITS OWN validation rows.
  So a northern model can be more sensitive without flooding the south
  with false alarms, and a southern model can be stricter without
  missing northern fires. That is the whole point of the split.

  What to expect -- honestly, before running it:
    - Recall in the north SHOULD go up. That is the most likely gain.
    - Precision in the north will probably stay low anyway, because the
      base rate there is 0.06-0.08%: even a good ranking produces many
      false alarms per real fire. Precision in the south may improve a
      little, because its model is tuned to the south alone.
    - Overall PR-AUC may improve only modestly, or not at all. The
      missing piece (ignition: lightning / human spark) is still missing.
    - North-Coastal is a small-data warning: it has only 520 fires in
      all 10 years, so its training set has only a few hundred positive
      rows. Its numbers will be noisy -- a couple of fires either way
      moves recall by a whole percent. Do not over-read small changes
      there; South-Interior (8,533 fires) is where the numbers are solid.

  How to compare fairly with the global model:
    The script prints a per-region table AND a pooled table. The pooled
    table combines the four regional models' predictions on all of
    validation 2022-2023 and scores them as one system -- those are the
    numbers to compare against the global lat/lon table
    (reports/model_validation_latlon.csv: RF PR-AUC 0.022, ROC-AUC 0.858,
    recall 0.763, precision 0.011, F1 0.023). Per-region recall is the
    second comparison: did North-Coastal misses fall from 72%?

What this script does, in order
--------------------------------
1. Loads the lag panel (data/processed/panel_lags_2015-2024.parquet).
2. Splits BY YEAR, never randomly: train 2015-2021, validate 2022-2023.
   Test 2024 is NOT touched.
3. For each of the 4 regions, trains logistic regression, decision tree
   and random forest on that region's training rows only, with the same
   14 features as the lat/lon run (7 FWI codes + 5 lags + latitude +
   longitude -- latitude/longitude still vary inside a region, so they
   stay as features) and the same model settings (LR maxIter 100,
   regParam 0.01; tree depth 5; forest 50 trees, depth 8; seed 42).
4. Scores each regional model on its own validation rows (PR-AUC,
   ROC-AUC, recall/precision/F1 at its own best-F1 threshold).
5. Pools the four regional models' predictions and scores the combined
   system on all of validation, for a like-for-like comparison with the
   global model.
6. Saves reports/model_validation_per_region.csv (per-region rows) and
   reports/model_validation_per_region_pooled.csv (pooled rows).

How to run (from the project root, in the .bcwild_venv environment)
-------------------------------------------------------------------
    python src/models/train_models_per_region.py

Expect it to take longer than one global run -- it trains 12 models
(3 models x 4 regions) instead of 3. Java 17 must be active.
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
OUT = ROOT / "reports" / "model_validation_per_region.csv"
OUT_POOLED = ROOT / "reports" / "model_validation_per_region_pooled.csv"

FEATURES = ["FFMC", "DMC", "DC", "ISI", "BUI", "FWI", "DSR",
            "FWI_mean_3d", "FWI_mean_7d", "FWI_mean_14d",
            "DMC_mean_7d", "DC_mean_7d", "latitude", "longitude"]
LABEL = "fire_next_day"
REGIONS = ["North-Coastal", "North-Interior", "South-Coastal", "South-Interior"]


def region_of(lat: float, lon: float) -> str:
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


def build_models():
    """The same three models as the lat/lon run, so results are comparable."""
    assembler = VectorAssembler(inputCols=FEATURES, outputCol="features_raw")
    scaler = StandardScaler(
        inputCol="features_raw", outputCol="features", withMean=True, withStd=True
    )
    return {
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", default=str(PANEL), help="Panel Parquet path")
    parser.add_argument("--out", default=str(OUT), help="Per-region CSV path")
    parser.add_argument("--out-pooled", default=str(OUT_POOLED),
                        help="Pooled CSV path")
    args = parser.parse_args()

    spark = (
        SparkSession.builder.appName("BC_WildFire Step 3 modelling (per-region)")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    panel = spark.read.parquet(args.panel)
    panel = panel.withColumn("year", col("date").substr(1, 4).cast("int"))
    # Region column, same rule as exploration Step 4.2.
    panel = panel.withColumn(
        "region",
        when((col("latitude") >= 55) & (col("longitude") < -125), lit("North-Coastal"))
        .when((col("latitude") >= 55) & (col("longitude") >= -125), lit("North-Interior"))
        .when((col("latitude") < 55) & (col("longitude") < -125), lit("South-Coastal"))
        .otherwise(lit("South-Interior")),
    )
    train_all = panel.filter(col("year") <= 2021).cache()
    valid_all = panel.filter(col("year").between(2022, 2023)).cache()
    print(f"Train 2015-2021: {train_all.count():,} rows; "
          f"validate 2022-2023: {valid_all.count():,} rows "
          f"(test 2024 is NOT touched by this script)")

    pr_eval = BinaryClassificationEvaluator(
        labelCol=LABEL, rawPredictionCol="rawPrediction", metricName="areaUnderPR"
    )
    roc_eval = BinaryClassificationEvaluator(
        labelCol=LABEL, rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    )

    per_region_rows = []
    # Pooled predictions per model: one Spark DataFrame per region, unioned.
    pooled_preds = {name: [] for name in build_models()}
    pooled_pdfs = {name: [] for name in build_models()}

    for reg in REGIONS:
        train = train_all.filter(col("region") == reg).cache()
        valid = valid_all.filter(col("region") == reg).cache()
        n_train = train.count()
        n_valid = valid.count()
        n_pos = train.filter(col(LABEL) == 1).count()
        n_neg = n_train - n_pos
        n_valid_pos = valid.filter(col(LABEL) == 1).count()
        print(f"\n=== {reg}: train {n_train:,} rows, {n_pos:,} fires "
              f"({n_pos / n_train:.3%}); validate {n_valid:,} rows, "
              f"{n_valid_pos:,} fires ({n_valid_pos / n_valid:.3%}) ===")
        if n_pos == 0:
            print("  No fires in training for this region -- skipping.")
            continue
        # Class weights from THIS region's own training fire rate.
        w_pos = n_train / (2 * n_pos)
        w_neg = n_train / (2 * n_neg)
        print(f"  Class weights: fire rows x{w_pos:.1f}, "
              f"non-fire rows x{w_neg:.2f}")
        train_w = train.withColumn(
            "weight", when(col(LABEL) == 1, lit(w_pos)).otherwise(lit(w_neg))
        )
        per_region_rows.append({
            "region": reg, "model": "always_no_fire (baseline)",
            "pr_auc": round(n_valid_pos / n_valid, 3), "roc_auc": 0.5,
            "threshold": "-", "recall": 0.0, "precision": 0.0, "f1": 0.0,
            "accuracy": round(1 - n_valid_pos / n_valid, 4),
            "train_fires": n_pos, "valid_fires": n_valid_pos,
        })

        for name, pipeline in build_models().items():
            print(f"  Training {name} ...")
            model = pipeline.fit(train_w)
            pred = model.transform(valid)
            pdf = (
                pred.select(LABEL, "probability", "latitude", "longitude")
                .toPandas()
            )
            pdf["prob"] = pdf["probability"].apply(lambda v: float(v[1]))
            pdf = pdf.rename(columns={LABEL: "label"})
            pr_auc = pr_eval.evaluate(pred)
            roc_auc = roc_eval.evaluate(pred)
            bt = best_threshold(pdf[["label", "prob"]])
            print(f"    PR-AUC {pr_auc:.3f}  ROC-AUC {roc_auc:.3f}  "
                  f"best threshold {bt['threshold']}: recall {bt['recall']}, "
                  f"precision {bt['precision']}, F1 {bt['f1']} "
                  f"({bt['fn']} of {bt['tp'] + bt['fn']} fires missed)")
            per_region_rows.append({
                "region": reg, "model": name,
                "pr_auc": round(pr_auc, 3), "roc_auc": round(roc_auc, 3),
                "threshold": bt["threshold"],
                "recall": bt["recall"], "precision": bt["precision"],
                "f1": bt["f1"], "accuracy": bt["accuracy"],
                "train_fires": n_pos, "valid_fires": n_valid_pos,
            })
            # Keep this region's predictions for the pooled score: apply
            # THIS region's own threshold, then combine across regions.
            pdf["pred"] = (pdf["prob"] >= bt["threshold"]).astype(int)
            pooled_pdfs[name].append(pdf[["label", "prob", "pred"]])
            pooled_preds[name].append(
                pred.select(LABEL, "rawPrediction")
            )
        train.unpersist()
        valid.unpersist()

    # --- Pooled: the four regional models scored as one system --------
    pooled_rows = []
    n_valid_all = valid_all.count()
    n_valid_pos_all = valid_all.filter(col(LABEL) == 1).count()
    pooled_rows.append({
        "model": "always_no_fire (baseline)",
        "pr_auc": round(n_valid_pos_all / n_valid_all, 3), "roc_auc": 0.5,
        "threshold": "per-region", "recall": 0.0, "precision": 0.0,
        "f1": 0.0, "accuracy": round(1 - n_valid_pos_all / n_valid_all, 4),
    })
    for name in pooled_preds:
        if not pooled_preds[name]:
            continue
        union_pred = pooled_preds[name][0]
        for other in pooled_preds[name][1:]:
            union_pred = union_pred.union(other)
        pr_auc = pr_eval.evaluate(union_pred)
        roc_auc = roc_eval.evaluate(union_pred)
        pdf = pd.concat(pooled_pdfs[name], ignore_index=True)
        tp = int(((pdf["pred"] == 1) & (pdf["label"] == 1)).sum())
        fp = int(((pdf["pred"] == 1) & (pdf["label"] == 0)).sum())
        fn = int(((pdf["pred"] == 0) & (pdf["label"] == 1)).sum())
        tn = int(((pdf["pred"] == 0) & (pdf["label"] == 0)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        pooled_rows.append({
            "model": name,
            "pr_auc": round(pr_auc, 3), "roc_auc": round(roc_auc, 3),
            "threshold": "per-region",
            "recall": round(recall, 3), "precision": round(precision, 3),
            "f1": round(f1, 3),
            "accuracy": round((tp + tn) / len(pdf), 4),
        })
        print(f"\nPooled {name}: PR-AUC {pr_auc:.3f}  ROC-AUC {roc_auc:.3f}  "
              f"recall {recall:.3f}  precision {precision:.3f}  F1 {f1:.3f}")

    table = pd.DataFrame(per_region_rows)
    print("\n=== Per-region validation results (2022-2023) ===")
    print(table.to_string(index=False))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"\nSaved per-region table to {args.out}")

    pooled_table = pd.DataFrame(pooled_rows)
    print("\n=== Pooled validation results (all regions combined) ===")
    print(pooled_table.to_string(index=False))
    pooled_table.to_csv(args.out_pooled, index=False)
    print(f"Saved pooled table to {args.out_pooled}")
    print("\nCompare the pooled table with reports/model_validation_latlon.csv "
          "(global model: RF PR-AUC 0.022, ROC-AUC 0.858, recall 0.763, "
          "precision 0.011, F1 0.023), and compare per-region recall with "
          "the global model's missed-fire rates (North-Coastal 72.1%, "
          "North-Interior 61.1%, South-Coastal 29.6%, South-Interior 10.8%).")
    spark.stop()


if __name__ == "__main__":
    main()
