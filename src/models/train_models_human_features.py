"""
Step 3e — Retrain with the human-ignition features added.
Big Data wildfire project (CSCI 6686).

In plain words, what this is and when to run it:
  This is the retraining step AFTER the check script. Only run it
  once python src/features/check_human_features.py has shown that
  human-fire square-days sit clearly closer to roads and people than
  lightning-fire square-days do. If the check showed the two groups
  look the same, do NOT run this — the features carry no cause
  signal, and retraining would just burn time. Say so in the report
  instead.

  If the check did show a real difference, this script asks the one
  question the check cannot answer: do the new features actually
  improve the MODELS? It retrains the same three models (logistic
  regression, decision tree, random forest) with 18 features instead
  of 14 — the old 14 (7 FWI codes + 5 lags + latitude + longitude)
  plus the 4 new static human features:
    dist_road_km, road_km_in_square, population, pop_3x3
  It does this twice: once for any-fire (the global model, directly
  comparable with the lat/lon run), and once per cause (lightning
  only, human only), plus the union test (alarm if EITHER cause
  model says fire).

  Why the per-cause run matters most here: the new features are a
  human-ignition mechanism, so the human-only model is the one that
  should improve. If the human model improves and the lightning
  model does not, that is exactly the pattern the mechanism predicts
  — and it is a finding in its own right. If neither improves, the
  features separate the causes on average but do not help the
  models rank square-days, which is also worth reporting.

What this script does NOT do:
  - It does not touch test 2024. Train 2015-2021, validate
    2022-2023, exactly as before.
  - It does not use the cause as an input feature. The cause
    columns are labels only, as in the cause-split script. The four
    new features are known at prediction time (roads and population
    do not change day to day), so there is no leakage.
  - It does not drop latitude/longitude. The new features sit
    ALONGSIDE the location proxy, so the model can use both.

What it needs (all already built by the earlier steps):
  - data/processed/panel_causes_lags_2015-2024.parquet
    (from src/data/add_cause_labels.py --panel
     data/processed/panel_lags_2015-2024.parquet)
  - data/processed/human_features.parquet
    (from src/features/build_human_features.py)
  If either file is missing, the script stops with a clear message
  instead of training on the wrong data.

How to run (from the project root, in the .bcwild_venv environment)
-------------------------------------------------------------------
    python src/features/check_human_features.py   # FIRST — read the result
    python src/models/train_models_human_features.py

Expect it to take about three times as long as one lat/lon run —
it trains 9 models (3 models x any-fire + lightning + human).
Java 17 must be active.

Outputs:
  - reports/model_validation_human_features.csv
    (global + per-cause rows, same columns as the earlier tables)
  - reports/model_validation_human_features_union.csv
    (union rows, alarm if either cause model fires)

Compare against, all on validation 2022-2023:
  - global lat/lon run (reports/model_validation_latlon.csv):
    RF PR-AUC 0.022, ROC-AUC 0.858, recall 0.763, precision 0.011
  - cause split, 14 features (reports/model_validation_causes.csv):
    RF lightning PR-AUC 0.017 / ROC 0.857 / recall 0.743;
    RF human PR-AUC 0.007 / ROC 0.881 / recall 0.830
  - cause union, 14 features
    (reports/model_validation_causes_union.csv):
    RF union recall 0.818, precision 0.010;
    DT union recall 0.922, precision 0.007
  The question is whether the 18-feature rows beat the matching
  14-feature rows — per cause first, global second.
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
OUT = ROOT / "reports" / "model_validation_human_features.csv"
OUT_UNION = ROOT / "reports" / "model_validation_human_features_union.csv"

# The same 14 features as the lat/lon run, plus the 4 human features.
FEATURES = ["FFMC", "DMC", "DC", "ISI", "BUI", "FWI", "DSR",
            "FWI_mean_3d", "FWI_mean_7d", "FWI_mean_14d",
            "DMC_mean_7d", "DC_mean_7d", "latitude", "longitude",
            "dist_road_km", "road_km_in_square", "population", "pop_3x3"]
ANY_FIRE = "fire_next_day"
CAUSES = {
    "lightning": "fire_next_day_lightning",
    "human": "fire_next_day_human",
}
# Unknown cause is counted, never modelled (only 261 fires in 10 years).
UNKNOWN_LABEL = "fire_next_day_unknown"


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


def train_and_score(spark, train_all, valid_all, label, task_name):
    """Train the three models on one label; return rows + per-model frames.

    Returns (rows, pdfs) where pdfs maps model name -> pandas frame with
    date/latitude/longitude, the label, any-fire, probability and prediction
    at the model's best-F1 threshold. Used for the union test.
    """
    n_train = train_all.count()
    n_pos = train_all.filter(col(label) == 1).count()
    n_neg = n_train - n_pos
    n_valid = valid_all.count()
    n_valid_pos = valid_all.filter(col(label) == 1).count()
    print(f"\n=== {task_name}: train {n_train:,} rows, {n_pos:,} fires "
          f"({n_pos / n_train:.3%}); validate {n_valid:,} rows, "
          f"{n_valid_pos:,} fires ({n_valid_pos / n_valid:.3%}) ===")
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
        "pr_auc": round(n_valid_pos / n_valid, 3), "roc_auc": 0.5,
        "threshold": "-", "recall": 0.0, "precision": 0.0, "f1": 0.0,
        "accuracy": round(1 - n_valid_pos / n_valid, 4),
        "train_fires": n_pos, "valid_fires": n_valid_pos,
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
        pred = model.transform(valid_all)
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
        bt = best_threshold(pdf[["label", "prob"]])
        print(f"    PR-AUC {pr_auc:.3f}  ROC-AUC {roc_auc:.3f}  "
              f"best threshold {bt['threshold']}: recall {bt['recall']}, "
              f"precision {bt['precision']}, F1 {bt['f1']} "
              f"({bt['fn']} of {bt['tp'] + bt['fn']} fires missed)")
        rows.append({
            "task": task_name, "model": name,
            "pr_auc": round(pr_auc, 3), "roc_auc": round(roc_auc, 3),
            "threshold": bt["threshold"],
            "recall": bt["recall"], "precision": bt["precision"],
            "f1": bt["f1"], "accuracy": bt["accuracy"],
            "train_fires": n_pos, "valid_fires": n_valid_pos,
        })
        pdf["pred"] = (pdf["prob"] >= bt["threshold"]).astype(int)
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
    parser.add_argument("--out", default=str(OUT), help="Results CSV path")
    parser.add_argument("--out-union", default=str(OUT_UNION),
                        help="Union CSV path")
    args = parser.parse_args()

    spark = (
        SparkSession.builder.appName("BC_WildFire Step 3e (human features)")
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
    for needed in FEATURES[14:]:
        if needed not in feats.columns:
            raise SystemExit(
                f"Human features file has no {needed} column -- did you run "
                f"src/features/build_human_features.py first?\n"
                f"Expected file: {args.features}")
    # Join the static per-square features onto the panel by square.
    # The feature table was built from these same panel squares, so
    # every panel row should find exactly one feature row.
    panel = panel.join(feats, on=["latitude", "longitude"], how="left")
    n_missing = panel.filter(col("dist_road_km").isNull()).count()
    if n_missing:
        raise SystemExit(
            f"{n_missing:,} panel rows found no human-feature row. "
            f"Re-run src/features/build_human_features.py — it builds "
            f"features from the panel's own squares, so none should miss.")
    print(f"Joined human features onto the panel: {len(FEATURES)} features "
          f"(14 old + 4 new), no missing squares.")

    panel = panel.withColumn("year", col("date").substr(1, 4).cast("int"))
    train_all = panel.filter(col("year") <= 2021).cache()
    valid_all = panel.filter(col("year").between(2022, 2023)).cache()
    print(f"Train 2015-2021: {train_all.count():,} rows; "
          f"validate 2022-2023: {valid_all.count():,} rows "
          f"(test 2024 is NOT touched by this script)")

    all_rows = []
    # 1. Global any-fire model with 18 features — the direct
    #    comparison with the 14-feature lat/lon run.
    rows, _ = train_and_score(spark, train_all, valid_all, ANY_FIRE, "any_fire")
    all_rows.extend(rows)

    # 2. One model per cause, with 18 features. The human model is
    #    the one the new features should help most.
    cause_pdfs = {}
    for cause, label in CAUSES.items():
        rows, pdfs = train_and_score(spark, train_all, valid_all, label, cause)
        all_rows.extend(rows)
        cause_pdfs[cause] = pdfs

    # 3. Union: alarm if EITHER cause model says fire, scored
    #    against the original any-fire label.
    union_rows = []
    n_valid_all = valid_all.count()
    n_any_all = valid_all.filter(col(ANY_FIRE) == 1).count()
    union_rows.append({
        "model": "always_no_fire (baseline)",
        "pr_auc": round(n_any_all / n_valid_all, 3), "roc_auc": 0.5,
        "threshold": "per-cause", "recall": 0.0, "precision": 0.0,
        "f1": 0.0, "accuracy": round(1 - n_any_all / n_valid_all, 4),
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
            "threshold": "per-cause",
            "recall": round(recall, 3), "precision": round(precision, 3),
            "f1": round(f1, 3),
            "accuracy": round((tp + tn) / len(both), 4),
        })
        print(f"\nUnion {name} (lightning OR human alarm): recall {recall:.3f}  "
              f"precision {precision:.3f}  F1 {f1:.3f}  "
              f"({fn} of {tp + fn} any-fire rows missed)")

    table = pd.DataFrame(all_rows)
    print("\n=== Validation results with human features, 2022-2023 ===")
    print(table.to_string(index=False))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"\nSaved table to {args.out}")

    union_table = pd.DataFrame(union_rows)
    print("\n=== Union validation results (alarm if either cause model fires) ===")
    print(union_table.to_string(index=False))
    union_table.to_csv(args.out_union, index=False)
    print(f"Saved union table to {args.out_union}")
    print("\nCompare the 18-feature rows with the matching 14-feature rows: "
          "global lat/lon RF PR-AUC 0.022 / recall 0.763; cause-split RF "
          "lightning 0.017 / 0.743, human 0.007 / 0.830; union RF recall "
          "0.818. The human-cause row is the one to look at first.")
    spark.stop()


if __name__ == "__main__":
    main()
