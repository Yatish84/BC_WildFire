"""
Step 4 — The once-only test on 2024.
Big Data wildfire project (CSCI 6686).

In plain words, what this is and when to run it:
  Everything so far was chosen on validation 2022-2023. This script
  is the honest final exam: train on ALL pre-2024 data (2015-2023)
  and score ONCE on 2024, which no model, threshold or feature
  choice has ever seen. It reports both systems in one pass:
    * the global any-fire models (26 features), and
    * the union (alarm if EITHER cause model fires), also 26 features.
  Which one is the "primary" system is decided BEFORE running, on
  validation: global random forest has the best F1 (0.024) and the
  union random forest has the best recall (0.854). Both numbers are
  reported; the primary is the one you picked on validation.

  THE RULE THAT MAKES THIS HONEST: the thresholds are FIXED, taken
  from the validation run — 0.5 everywhere except the human decision
  tree at 0.3. This script does NOT scan thresholds on 2024. Picking
  a threshold on the test year would be tuning on the test, and the
  number would no longer be an honest estimate.

  After this run, do NOT retrain, re-tune or re-pick based on the
  2024 numbers. The number is the number. If 2024 is disappointing,
  that goes in the report as a finding, and any fix is a new
  experiment judged on validation first.

  Guardrail: if reports/model_test2024.csv already exists, the
  script stops instead of overwriting it, so the test cannot be
  re-run casually after seeing the result. Pass --overwrite only if
  a run crashed part-way and wrote no complete results.

What it needs (all already built):
  - data/processed/panel_causes_lags_2015-2024.parquet
  - data/processed/human_features.parquet
  - data/processed/storm_features.parquet

How to run (from the project root, in the .bcwild_venv environment)
-------------------------------------------------------------------
    python src/models/train_models_test2024.py

Expect it to take about as long as one retraining run (9 models).
Java 17 must be active.

Outputs:
  - reports/model_test2024.csv
    (global + per-cause rows on 2024, at the fixed validation thresholds)
  - reports/model_test2024_union.csv
    (union rows on 2024)

Validation numbers this test is being judged against (2022-2023,
26 features, reports/model_validation_storm_features.csv):
  - global RF: PR-AUC 0.024, ROC 0.880, recall 0.817, F1 0.024
  - lightning RF: PR-AUC 0.021, ROC 0.895, recall 0.816
  - human RF: PR-AUC 0.012, ROC 0.925, recall 0.863
  - union RF: recall 0.854, precision 0.011, F1 0.022
  2024 has 1,261 fire square-days in the panel (test year, fairly
  typical: 0.258% fire rate). Expect the test numbers to be a little
  lower than validation — that is normal, not a failure.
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
PANEL = ROOT / "data" / "processed" / "panel_causes_lags_2015-2024.parquet"
HUMAN_FEATURES = ROOT / "data" / "processed" / "human_features.parquet"
STORM_FEATURES = ROOT / "data" / "processed" / "storm_features.parquet"
OUT = ROOT / "reports" / "model_test2024.csv"
OUT_UNION = ROOT / "reports" / "model_test2024_union.csv"

# The same 26 features as the storm-features run.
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
UNKNOWN_LABEL = "fire_next_day_unknown"

# Thresholds chosen on VALIDATION 2022-2023 (the best-F1 thresholds from
# the storm-features run). Fixed here — never scanned on 2024.
FIXED_THRESHOLDS = {
    "any_fire": {"logistic_regression": 0.5, "decision_tree": 0.5,
                 "random_forest": 0.5},
    "lightning": {"logistic_regression": 0.5, "decision_tree": 0.5,
                  "random_forest": 0.5},
    "human": {"logistic_regression": 0.5, "decision_tree": 0.3,
              "random_forest": 0.5},
}


def region_of(lat: float, lon: float) -> str:
    """Same rough regions as exploration Step 4.2 (not official fire centres)."""
    ns = "North" if lat >= 55 else "South"
    ci = "Coastal" if lon < -125 else "Interior"
    return f"{ns}-{ci}"


def metrics_at_threshold(pdf: pd.DataFrame, threshold: float) -> dict:
    """Recall/precision/F1/accuracy at one FIXED threshold.

    pdf has columns: label (0/1), prob (model probability of fire).
    """
    pred = (pdf["prob"] >= threshold).astype(int)
    tp = int(((pred == 1) & (pdf["label"] == 1)).sum())
    fp = int(((pred == 1) & (pdf["label"] == 0)).sum())
    fn = int(((pred == 0) & (pdf["label"] == 1)).sum())
    tn = int(((pred == 0) & (pdf["label"] == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "f1": round(f1, 3),
        "recall": round(recall, 3),
        "precision": round(precision, 3),
        "accuracy": round((tp + tn) / len(pdf), 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def build_models(label: str):
    """The same three models as the lat/lon run, for one label."""
    assembler = VectorAssembler(inputCols=FEATURES, outputCol="features_raw")
    scaler = StandardScaler(
        inputCol="features_raw", outputCol="features", withMean=True, withStd=True
    )
    return {
        "logistic_regression": Pipeline(stages=[
            assembler, scaler,
            LogisticRegression(
                featuresCol="features", labelCol=label, weightCol="weight",
                maxIter=100, regParam=0.01,
            ),
        ]),
        "decision_tree": Pipeline(stages=[
            assembler,
            DecisionTreeClassifier(
                featuresCol="features_raw", labelCol=label, weightCol="weight",
                maxDepth=5, seed=42,
            ),
        ]),
        "random_forest": Pipeline(stages=[
            assembler,
            RandomForestClassifier(
                featuresCol="features_raw", labelCol=label, weightCol="weight",
                numTrees=50, maxDepth=8, seed=42,
            ),
        ]),
    }


def train_and_score_test(spark, train_all, test_all, label, task_name):
    """Train on 2015-2023, score ONCE on 2024 at the fixed threshold.

    Returns (rows, pdfs) where pdfs maps model name -> pandas frame with
    date/latitude/longitude, the label, any-fire, probability and prediction
    at the fixed threshold. Used for the union test.
    """
    n_train = train_all.count()
    n_pos = train_all.filter(col(label) == 1).count()
    n_neg = n_train - n_pos
    n_test = test_all.count()
    n_test_pos = test_all.filter(col(label) == 1).count()
    print(f"\n=== {task_name}: train 2015-2023 {n_train:,} rows, "
          f"{n_pos:,} fires ({n_pos / n_train:.3%}); "
          f"TEST 2024 {n_test:,} rows, {n_test_pos:,} fires "
          f"({n_test_pos / n_test:.3%}) ===")
    if n_pos == 0:
        print("  No fires for this label in training -- skipping.")
        return [], {}
    w_pos = n_train / (2 * n_pos)
    w_neg = n_train / (2 * n_neg)
    print(f"  Class weights: fire rows x{w_pos:.1f}, "
          f"non-fire rows x{w_neg:.2f}")
    train_w = train_all.withColumn(
        "weight", when(col(label) == 1, lit(w_pos)).otherwise(lit(w_neg))
    )
    rows = [{
        "task": task_name, "model": "always_no_fire (baseline)",
        "pr_auc": round(n_test_pos / n_test, 3), "roc_auc": 0.5,
        "threshold": "-", "recall": 0.0, "precision": 0.0, "f1": 0.0,
        "accuracy": round(1 - n_test_pos / n_test, 4),
        "train_fires": n_pos, "test_fires": n_test_pos,
    }]
    pr_eval = BinaryClassificationEvaluator(
        labelCol=label, rawPredictionCol="rawPrediction",
        metricName="areaUnderPR",
    )
    roc_eval = BinaryClassificationEvaluator(
        labelCol=label, rawPredictionCol="rawPrediction",
        metricName="areaUnderROC",
    )
    pdfs = {}
    for name, pipeline in build_models(label).items():
        print(f"  Training {name} ...")
        model = pipeline.fit(train_w)
        pred = model.transform(test_all)
        # NOTE: for the any-fire task, label IS ANY_FIRE ("fire_next_day").
        # Selecting it twice would give two columns with the same name,
        # and the rename below would then lose the "label" column
        # (a dict cannot hold the same key twice) — KeyError: 'label'.
        # So select each column once, and copy label into any_fire.
        cols = ["date", "latitude", "longitude", label, "probability"]
        if label != ANY_FIRE:
            cols.append(ANY_FIRE)
        pdf = pred.select(*cols).toPandas()
        pdf["prob"] = pdf["probability"].apply(lambda v: float(v[1]))
        pdf = pdf.rename(columns={label: "label"})
        if label != ANY_FIRE:
            pdf = pdf.rename(columns={ANY_FIRE: "any_fire"})
        else:
            pdf["any_fire"] = pdf["label"]
        pr_auc = pr_eval.evaluate(pred)
        roc_auc = roc_eval.evaluate(pred)
        threshold = FIXED_THRESHOLDS[task_name][name]
        mt = metrics_at_threshold(pdf[["label", "prob"]], threshold)
        print(f"    PR-AUC {pr_auc:.3f}  ROC-AUC {roc_auc:.3f}  "
              f"fixed threshold {threshold}: recall {mt['recall']}, "
              f"precision {mt['precision']}, F1 {mt['f1']} "
              f"({mt['fn']} of {mt['tp'] + mt['fn']} fires missed)")
        rows.append({
            "task": task_name, "model": name,
            "pr_auc": round(pr_auc, 3), "roc_auc": round(roc_auc, 3),
            "threshold": mt["threshold"],
            "recall": mt["recall"], "precision": mt["precision"],
            "f1": mt["f1"], "accuracy": mt["accuracy"],
            "train_fires": n_pos, "test_fires": n_test_pos,
        })
        pdf["pred"] = (pdf["prob"] >= threshold).astype(int)
        pdf["region"] = [
            region_of(la, lo)
            for la, lo in zip(pdf["latitude"], pdf["longitude"])
        ]
        fn_by_region = pdf[(pdf["label"] == 1) & (pdf["pred"] == 0)]
        print(f"    False negatives (missed fires) by region:")
        for reg, grp in pdf[pdf["label"] == 1].groupby("region"):
            missed = len(fn_by_region[fn_by_region["region"] == reg])
            print(f"      {reg}: {missed} missed of {len(grp)} fires "
                  f"({missed / len(grp):.1%} missed)")
        pdfs[name] = pdf[
            ["date", "latitude", "longitude", "any_fire", "prob", "pred"]
        ].rename(columns={"prob": f"prob_{task_name}",
                          "pred": f"pred_{task_name}"})
    return rows, pdfs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", default=str(PANEL), help="Cause-labelled panel path")
    parser.add_argument("--features", default=str(HUMAN_FEATURES),
                        help="Per-square human features parquet")
    parser.add_argument("--storm-features", default=str(STORM_FEATURES),
                        help="Per-square-day storm features parquet")
    parser.add_argument("--out", default=str(OUT), help="Results CSV path")
    parser.add_argument("--out-union", default=str(OUT_UNION),
                        help="Union CSV path")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow overwriting an existing test result "
                             "(only for a crashed run that wrote nothing)")
    args = parser.parse_args()

    if Path(args.out).exists() and not args.overwrite:
        raise SystemExit(
            f"{args.out} already exists — the test has already been run. "
            f"This guardrail stops the test being re-run after seeing the "
            f"result. Pass --overwrite only if an earlier run crashed "
            f"before writing complete results.")

    spark = (
        SparkSession.builder.appName("BC_WildFire Step 4 (test 2024)")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    panel = spark.read.parquet(args.panel)
    for needed in list(CAUSES.values()) + [ANY_FIRE, UNKNOWN_LABEL]:
        if needed not in panel.columns:
            raise SystemExit(
                f"Panel has no {needed} column -- did you run "
                f"src/data/add_cause_labels.py on this panel first?\n"
                f"Expected panel: {args.panel}")
    feats = spark.read.parquet(args.features)
    for needed in FEATURES[14:18]:
        if needed not in feats.columns:
            raise SystemExit(
                f"Human features file has no {needed} column -- did you run "
                f"src/features/build_human_features.py first?\n"
                f"Expected file: {args.features}")
    storm = spark.read.parquet(args.storm_features)
    for needed in FEATURES[18:]:
        if needed not in storm.columns:
            raise SystemExit(
                f"Storm features file has no {needed} column -- did you run "
                f"src/features/build_storm_features.py first?\n"
                f"Expected file: {args.storm_features}")
    panel = panel.join(feats, on=["latitude", "longitude"], how="left")
    n_missing = panel.filter(col("dist_road_km").isNull()).count()
    if n_missing:
        raise SystemExit(
            f"{n_missing:,} panel rows found no human-feature row.")
    panel = panel.join(
        storm, on=["date", "latitude", "longitude"], how="left")
    n_missing = panel.filter(col("cape_max_1d").isNull()).count()
    if n_missing:
        raise SystemExit(
            f"{n_missing:,} panel rows found no storm-feature row.")
    print(f"Joined human + storm features onto the panel: {len(FEATURES)} "
          f"features (18 old + 8 new), no missing squares.")

    panel = panel.withColumn("year", col("date").substr(1, 4).cast("int"))
    train_all = panel.filter(col("year") <= 2023).cache()
    test_all = panel.filter(col("year") == 2024).cache()
    print(f"Train 2015-2023: {train_all.count():,} rows; "
          f"TEST 2024: {test_all.count():,} rows (scored exactly once)")

    all_rows = []
    # 1. Global any-fire models on 2024.
    rows, _ = train_and_score_test(spark, train_all, test_all, ANY_FIRE, "any_fire")
    all_rows.extend(rows)

    # 2. One model per cause on 2024.
    cause_pdfs = {}
    for cause, label in CAUSES.items():
        rows, pdfs = train_and_score_test(spark, train_all, test_all, label, cause)
        all_rows.extend(rows)
        cause_pdfs[cause] = pdfs

    # 3. Union on 2024: alarm if EITHER cause model says fire.
    union_rows = []
    n_test_all = test_all.count()
    n_any_all = test_all.filter(col(ANY_FIRE) == 1).count()
    union_rows.append({
        "model": "always_no_fire (baseline)",
        "pr_auc": round(n_any_all / n_test_all, 3), "roc_auc": 0.5,
        "threshold": "per-cause (fixed)", "recall": 0.0, "precision": 0.0,
        "f1": 0.0, "accuracy": round(1 - n_any_all / n_test_all, 4),
    })
    for name in build_models(ANY_FIRE):
        per_cause = {c: cause_pdfs[c].get(name) for c in CAUSES}
        if per_cause.get("lightning") is None or per_cause.get("human") is None:
            continue
        both = per_cause["lightning"].merge(
            per_cause["human"],
            on=["date", "latitude", "longitude", "any_fire"],
            how="inner",
        )
        both["pred_union"] = (
            (both["pred_lightning"] == 1) | (both["pred_human"] == 1)
        ).astype(int)
        tp = int(((both["pred_union"] == 1) & (both["any_fire"] == 1)).sum())
        fp = int(((both["pred_union"] == 1) & (both["any_fire"] == 0)).sum())
        fn = int(((both["pred_union"] == 0) & (both["any_fire"] == 1)).sum())
        tn = int(((both["pred_union"] == 0) & (both["any_fire"] == 0)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        union_rows.append({
            "model": name,
            "pr_auc": "n/a (two models, one ranking does not exist)",
            "roc_auc": "n/a",
            "threshold": "per-cause (fixed)",
            "recall": round(recall, 3), "precision": round(precision, 3),
            "f1": round(f1, 3),
            "accuracy": round((tp + tn) / len(both), 4),
        })
        print(f"\nUnion {name} (lightning OR human alarm): recall {recall:.3f}  "
              f"precision {precision:.3f}  F1 {f1:.3f}  "
              f"({fn} of {tp + fn} any-fire rows missed)")

    table = pd.DataFrame(all_rows)
    print("\n=== TEST 2024 results (once-only, fixed validation thresholds) ===")
    print(table.to_string(index=False))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"\nSaved table to {args.out}")

    union_table = pd.DataFrame(union_rows)
    print("\n=== Union TEST 2024 results (alarm if either cause model fires) ===")
    print(union_table.to_string(index=False))
    union_table.to_csv(args.out_union, index=False)
    print(f"Saved union table to {args.out_union}")
    print("\nDo NOT retrain or re-tune based on these numbers. Compare "
          "them with the validation numbers in the script header and "
          "report the difference honestly.")
    spark.stop()


if __name__ == "__main__":
    main()
