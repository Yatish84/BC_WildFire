"""
Step 3d — One model per fire cause: lightning fires vs human fires.
Big Data wildfire project (CSCI 6686).

In plain words, the idea and why it might work:
  Until now every model has had ONE label: "a fire started in this
  square tomorrow" (fire_next_day). But the fires behind that label
  are two different kinds of event mixed together:
    - lightning fires (NFDB CAUSE "N"), 9,692 of the 14,980 BC fires
      in Apr-Oct 2015-2024 (64.7%), and
    - human-caused fires (CAUSE "H"), 5,027 (33.6%).
  A lightning fire starts when a storm hits dry forest. A human fire
  starts when a person is near dry forest. Same dry weather, different
  spark. One model trying to learn both at once has to learn two
  different stories, and ends up learning neither well. This script
  trains the SAME three models twice -- once to predict lightning
  fires only, once to predict human fires only -- and compares them.
  If the human-only model is much stronger than the lightning-only
  one, that IS a finding: the predictable part of the problem is the
  human part, and the lightning part needs lightning data (see the
  ECCC enquiry draft). If both are equally weak, the problem is the
  weather features, not the mixing.

  What this script does NOT do: it does not train a model for the
  "unknown" cause (CAUSE "U", only 261 fires in 10 years -- far too
  few to learn from). Unknown-cause fires are counted in the checks
  below but no model is trained on them. A square-day can hold BOTH
  a lightning and a human fire; the labels are each ">=1 fire of
  this cause", so the two are not mutually exclusive.

What this script does, in order
--------------------------------
1. Loads the cause-labelled lag panel
   (data/processed/panel_causes_lags_2015-2024.parquet -- built by
   running: python src/data/add_cause_labels.py
              --panel data/processed/panel_lags_2015-2024.parquet).
   If you ran add_cause_labels.py without --panel, point --panel at
   data/processed/panel_causes_2015-2024.parquet instead (7 codes
   only, no lags -- the comparison with the lat/lon run would not
   be like-for-like, so the lag panel is the default).
2. Splits BY YEAR, never randomly: train 2015-2021, validate
   2022-2023. Test 2024 is NOT touched.
3. For each cause (lightning, human), trains logistic regression,
   decision tree and random forest on that cause's label only, with
   the SAME 14 features as the lat/lon run (7 FWI codes + 5 lags +
   latitude + longitude) and the SAME settings (LR maxIter 100,
   regParam 0.01; tree depth 5; forest 50 trees, depth 8; seed 42).
   Class weights are computed from THAT cause's own training fire
   rate, and the best-F1 threshold is picked on THAT cause's own
   validation rows -- same as the per-region script.
4. Scores each cause model on its own validation rows (PR-AUC,
   ROC-AUC, recall/precision/F1 at its own best-F1 threshold) and
   breaks false negatives down by region (same North/South at
   latitude 55, Coastal/Interior at longitude -125 split).
5. Union test: for each model type, raises an alarm if EITHER the
   lightning model OR the human model says fire (each at its own
   best threshold), and scores that combined alarm against the
   original any-fire label (fire_next_day). This asks whether two
   specialists together beat one generalist. The union has no
   single PR-AUC -- two different models' probabilities are not
   one ranking -- so it is scored by recall/precision/F1 only.
6. Saves reports/model_validation_causes.csv (per-cause rows) and
   reports/model_validation_causes_union.csv (union rows).

How to run (from the project root, in the .bcwild_venv environment)
-------------------------------------------------------------------
    python src/data/add_cause_labels.py --panel data/processed/panel_lags_2015-2024.parquet
    python src/models/train_models_by_cause.py

Expect it to take about twice as long as one lat/lon run -- it
trains 6 models (3 models x 2 causes) instead of 3. Java 17 must
be active. Compare the per-cause table with the global lat/lon
table (reports/model_validation_latlon.csv: RF PR-AUC 0.022,
ROC-AUC 0.858, recall 0.763, precision 0.011, F1 0.023) and with
each other: the gap between the human and lightning rows is the
result of this experiment.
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
OUT = ROOT / "reports" / "model_validation_causes.csv"
OUT_UNION = ROOT / "reports" / "model_validation_causes_union.csv"

FEATURES = ["FFMC", "DMC", "DC", "ISI", "BUI", "FWI", "DSR",
            "FWI_mean_3d", "FWI_mean_7d", "FWI_mean_14d",
            "DMC_mean_7d", "DC_mean_7d", "latitude", "longitude"]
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
    """The same three models as the lat/lon run, for one cause label."""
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", default=str(PANEL), help="Cause-labelled panel path")
    parser.add_argument("--out", default=str(OUT), help="Per-cause CSV path")
    parser.add_argument("--out-union", default=str(OUT_UNION),
                        help="Union CSV path")
    args = parser.parse_args()

    spark = (
        SparkSession.builder.appName("BC_WildFire Step 3 modelling (by cause)")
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
    panel = panel.withColumn("year", col("date").substr(1, 4).cast("int"))
    train_all = panel.filter(col("year") <= 2021).cache()
    valid_all = panel.filter(col("year").between(2022, 2023)).cache()
    print(f"Train 2015-2021: {train_all.count():,} rows; "
          f"validate 2022-2023: {valid_all.count():,} rows "
          f"(test 2024 is NOT touched by this script)")
    # Sanity check: the three cause labels should explain (almost) all
    # any-fire rows; a square-day can hold more than one kind of fire.
    n_any = valid_all.filter(col(ANY_FIRE) == 1).count()
    n_light = valid_all.filter(col(CAUSES["lightning"]) == 1).count()
    n_human = valid_all.filter(col(CAUSES["human"]) == 1).count()
    n_unk = valid_all.filter(col(UNKNOWN_LABEL) == 1).count()
    print(f"Validation any-fire rows: {n_any:,} = lightning {n_light:,} + "
          f"human {n_human:,} + unknown {n_unk:,} "
          f"(sum {n_light + n_human + n_unk:,}; a small excess means "
          f"some square-days hold two kinds of fire)")

    cause_rows = []
    # Union inputs: per model type, one probability frame per cause,
    # joined on (date, latitude, longitude) -- never by row position.
    union_pdfs = {name: {} for name in build_models(CAUSES["lightning"])}
    union_thresholds = {name: {} for name in build_models(CAUSES["lightning"])}

    for cause, label in CAUSES.items():
        n_train = train_all.count()
        n_pos = train_all.filter(col(label) == 1).count()
        n_neg = n_train - n_pos
        n_valid = valid_all.count()
        n_valid_pos = valid_all.filter(col(label) == 1).count()
        print(f"\n=== {cause}: train {n_train:,} rows, {n_pos:,} fires "
              f"({n_pos / n_train:.3%}); validate {n_valid:,} rows, "
              f"{n_valid_pos:,} fires ({n_valid_pos / n_valid:.3%}) ===")
        if n_pos == 0:
            print("  No fires of this cause in training -- skipping.")
            continue
        # Class weights from THIS cause's own training fire rate.
        w_pos = n_train / (2 * n_pos)
        w_neg = n_train / (2 * n_neg)
        print(f"  Class weights: fire rows x{w_pos:.1f}, "
              f"non-fire rows x{w_neg:.2f}")
        train_w = train_all.withColumn(
            "weight", when(col(label) == 1, lit(w_pos)).otherwise(lit(w_neg))
        )
        cause_rows.append({
            "cause": cause, "model": "always_no_fire (baseline)",
            "pr_auc": round(n_valid_pos / n_valid, 3), "roc_auc": 0.5,
            "threshold": "-", "recall": 0.0, "precision": 0.0, "f1": 0.0,
            "accuracy": round(1 - n_valid_pos / n_valid, 4),
            "train_fires": n_pos, "valid_fires": n_valid_pos,
        })

        pr_eval = BinaryClassificationEvaluator(
            labelCol=label, rawPredictionCol="rawPrediction",
            metricName="areaUnderPR",
        )
        roc_eval = BinaryClassificationEvaluator(
            labelCol=label, rawPredictionCol="rawPrediction",
            metricName="areaUnderROC",
        )
        for name, pipeline in build_models(label).items():
            print(f"  Training {name} ...")
            model = pipeline.fit(train_w)
            pred = model.transform(valid_all)
            pdf = (
                pred.select("date", "latitude", "longitude", label,
                            ANY_FIRE, "probability")
                .toPandas()
            )
            pdf["prob"] = pdf["probability"].apply(lambda v: float(v[1]))
            pdf = pdf.rename(columns={label: "label", ANY_FIRE: "any_fire"})
            pr_auc = pr_eval.evaluate(pred)
            roc_auc = roc_eval.evaluate(pred)
            bt = best_threshold(pdf[["label", "prob"]])
            print(f"    PR-AUC {pr_auc:.3f}  ROC-AUC {roc_auc:.3f}  "
                  f"best threshold {bt['threshold']}: recall {bt['recall']}, "
                  f"precision {bt['precision']}, F1 {bt['f1']} "
                  f"({bt['fn']} of {bt['tp'] + bt['fn']} {cause} fires missed)")
            cause_rows.append({
                "cause": cause, "model": name,
                "pr_auc": round(pr_auc, 3), "roc_auc": round(roc_auc, 3),
                "threshold": bt["threshold"],
                "recall": bt["recall"], "precision": bt["precision"],
                "f1": bt["f1"], "accuracy": bt["accuracy"],
                "train_fires": n_pos, "valid_fires": n_valid_pos,
            })
            # False negatives by region at this cause model's best threshold.
            pdf["pred"] = (pdf["prob"] >= bt["threshold"]).astype(int)
            pdf["region"] = [
                region_of(la, lo)
                for la, lo in zip(pdf["latitude"], pdf["longitude"])
            ]
            fn_by_region = pdf[(pdf["label"] == 1) & (pdf["pred"] == 0)]
            print(f"    False negatives (missed {cause} fires) by region:")
            for reg, grp in pdf[pdf["label"] == 1].groupby("region"):
                missed = len(fn_by_region[fn_by_region["region"] == reg])
                print(f"      {reg}: {missed} missed of {len(grp)} fires "
                      f"({missed / len(grp):.1%} missed)")
            union_pdfs[name][cause] = pdf[
                ["date", "latitude", "longitude", "any_fire", "prob", "pred"]
            ].rename(columns={"prob": f"prob_{cause}",
                              "pred": f"pred_{cause}"})
            union_thresholds[name][cause] = bt["threshold"]

    # --- Union: alarm if EITHER cause model says fire ------------------
    union_rows = []
    n_valid_all = valid_all.count()
    n_any_all = valid_all.filter(col(ANY_FIRE) == 1).count()
    union_rows.append({
        "model": "always_no_fire (baseline)",
        "pr_auc": round(n_any_all / n_valid_all, 3), "roc_auc": 0.5,
        "threshold": "per-cause", "recall": 0.0, "precision": 0.0,
        "f1": 0.0, "accuracy": round(1 - n_any_all / n_valid_all, 4),
    })
    for name, per_cause in union_pdfs.items():
        if "lightning" not in per_cause or "human" not in per_cause:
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

    table = pd.DataFrame(cause_rows)
    print("\n=== Per-cause validation results (2022-2023) ===")
    print(table.to_string(index=False))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"\nSaved per-cause table to {args.out}")

    union_table = pd.DataFrame(union_rows)
    print("\n=== Union validation results (alarm if either cause model fires) ===")
    print(union_table.to_string(index=False))
    union_table.to_csv(args.out_union, index=False)
    print(f"Saved union table to {args.out_union}")
    print("\nCompare the per-cause table with the global lat/lon table "
          "(reports/model_validation_latlon.csv: RF PR-AUC 0.022, "
          "ROC-AUC 0.858, recall 0.763, precision 0.011, F1 0.023), "
          "and compare the union table with it too: the union is the "
          "two specialists scored as one system on the original "
          "any-fire label.")
    spark.stop()


if __name__ == "__main__":
    main()
