"""XGBoost on the once-only test year, 2024.

Why this run, in plain words
----------------------------
The random forest has already been tested on 2024: the union system
caught 1,150 of 1,261 fires (recall 0.912), with about 1 in 100 alarms
real. XGBoost was then judged on validation 2022-2023 (Run 9) and won
there on the fair comparison: it ranks fires better (PR-AUC 0.029 vs
0.024) and is slightly more precise at the same recall. So testing
XGBoost on 2024 is a legitimate open call, but it is a SECOND test
on 2024, so both 2024 numbers (random forest AND XGBoost) must be
reported side by side in D2, never just the better one.

What it does
------------
Trains the SAME XGBoost setup as the validation run (Run 9), same
26 features, same 300 trees, depth 6, learning rate 0.1, same class
weights, on ALL pre-2024 data (2015-2023) and scores ONCE on 2024.
Three tasks, like every run: any-fire, lightning-only, human-only,
plus the union test (alarm if EITHER cause model fires).

THE RULE THAT MAKES THIS HONEST: the thresholds are FIXED at 0.5
for all three tasks, taken from the validation run
(reports/model_validation_gb.csv: best_threshold 0.5 everywhere).
This script does NOT scan thresholds on 2024. Picking a threshold
on the test year would be tuning on the test, and the number would
no longer be an honest estimate. Expect XGBoost's recall at 0.5 to
come in below the random forest's 0.912, on validation it was 0.693
(union) at the same threshold, because XGBoost is more conservative
and flags far fewer squares. That is the trade-off to report, not
a failure: fewer alarms, more missed fires.

Guardrail: if reports/model_test2024_gb.csv already exists, the
script stops instead of overwriting it, so the test cannot be
re-run casually after seeing the result. Pass --overwrite only if
a run crashed part-way and wrote no complete results.

What it needs (all already built):
  - data/processed/panel_causes_lags_2015-2024.parquet
  - data/processed/human_features.parquet
  - data/processed/storm_features.parquet
XGBoost is already installed from Run 9 (if it fails to load,
`brew install libomp` supplies the OpenMP runtime it needs).
No Java / Spark needed, this runs in plain Python, about 11
seconds per model on the validation run, so the whole test should
take a couple of minutes.

How to run (from the project root, in the .bcwild_venv environment)
-------------------------------------------------------------------
    python src/models/train_models_gb_test2024.py

Outputs:
  - reports/model_test2024_gb.csv
    (per-task metrics on 2024 at the fixed 0.5 threshold)
  - reports/model_test2024_gb_union.csv
    (union on 2024 at the fixed 0.5 thresholds)
  - reports/predictions_2024_gb.parquet
    (every 2024 square-day's probabilities, so XGBoost can later
    be compared with the random forest at the SAME recall, and so
    its missed fires can be analysed exactly like the RF ones)

Validation numbers this test is judged against (2022-2023,
26 features, reports/model_validation_gb.csv, threshold 0.5):
  - any-fire XGB: PR-AUC 0.029, ROC 0.890, recall 0.698, F1 0.033
  - lightning XGB: PR-AUC 0.028, ROC 0.904, recall 0.657, F1 0.034
  - human XGB: PR-AUC 0.010, ROC 0.916, recall 0.618, F1 0.015
  - union XGB: recall 0.693, precision 0.017, F1 0.034
2024 has 1,261 fire square-days in the panel (488,356 rows).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

# ---------------------------------------------------------------- features
# Same 26 features as the validation run (Run 9), in the same order.
FWI = ["FFMC", "DMC", "DC", "ISI", "BUI", "FWI", "DSR"]
LAGS = ["FWI_mean_3d", "FWI_mean_7d", "FWI_mean_14d", "DMC_mean_7d", "DC_mean_7d"]
GEO = ["latitude", "longitude"]
HUMAN = ["dist_road_km", "road_km_in_square", "population", "pop_3x3"]
STORM = ["cape_max_1d", "cp_mm_1d", "cape_max_7d", "cape_max_14d",
         "cp_sum_7d", "cp_sum_14d", "cape_days_above_500_14d",
         "cp_days_above_1mm_14d"]
FEATURES = FWI + LAGS + GEO + HUMAN + STORM
assert len(FEATURES) == 26 and len(set(FEATURES)) == 26, "feature list wrong"

TASKS = {
    "any_fire": "fire_next_day",
    "lightning": "fire_next_day_lightning",
    "human": "fire_next_day_human",
}

# Fixed thresholds from VALIDATION 2022-2023 (best-F1 threshold, 0.5 for
# every XGBoost task, see reports/model_validation_gb.csv).
# Never scanned on 2024.
FIXED_THRESHOLDS = {"any_fire": 0.5, "lightning": 0.5, "human": 0.5}

# Same XGBoost settings as the validation run.
XGB_PARAMS = dict(
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    n_jobs=-1,
    random_state=42,
)


def region(lat, lon):
    ns = "North" if lat >= 55 else "South"
    ew = "Coastal" if lon < -125 else "Interior"
    return f"{ns}-{ew}"


def fn_by_region(df, y_true, pred, label=""):
    print(f"  False negatives by region {label}:")
    tmp = pd.DataFrame({"region": [region(a, b) for a, b in
                                   zip(df["latitude"], df["longitude"])],
                        "fire": y_true, "pred": pred})
    for reg, grp in tmp.groupby("region"):
        fires = int(grp["fire"].sum())
        missed = int(((grp["fire"] == 1) & (grp["pred"] == 0)).sum())
        print(f"    {reg}: {missed}/{fires} missed ({100 * missed / max(fires, 1):.1f}%)")


def metrics_at_threshold(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    acc = (tp + tn) / len(y_true)
    return recall, precision, f1, acc, tp, fp, fn, tn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel",
                    default="data/processed/panel_causes_lags_2015-2024.parquet")
    ap.add_argument("--human", default="data/processed/human_features.parquet")
    ap.add_argument("--storm", default="data/processed/storm_features.parquet")
    ap.add_argument("--out", default="reports/model_test2024_gb.csv")
    ap.add_argument("--out-union",
                    default="reports/model_test2024_gb_union.csv")
    ap.add_argument("--save-probs",
                    default="reports/predictions_2024_gb.parquet",
                    help="Save every 2024 square-day's probabilities here "
                    "(date, latitude, longitude, the three fire labels, "
                    "prob_any, prob_lightning, prob_human). Pass --save-probs '' "
                    "to skip saving.")
    ap.add_argument("--overwrite", action="store_true",
                    help="Allow overwriting an existing test result (only "
                    "for a crashed run that wrote nothing).")
    args = ap.parse_args()

    if Path(args.out).exists() and not args.overwrite:
        raise SystemExit(
            f"{args.out} already exists, the test has already been run. "
            f"This guardrail stops the test being re-run after seeing the "
            f"result. Pass --overwrite only if an earlier run crashed "
            f"before writing complete results.")

    print("Loading panel and joining the human + storm features ...")
    cols = (["date"] + FEATURES[:14]  # FWI + lags + lat/lon live in the panel
            + list(TASKS.values()))
    panel = pd.read_parquet(args.panel, columns=cols)
    # Normalise keys before merging: dates to YYYY-MM-DD text, coords to
    # 2 decimals (all grid values are multiples of 0.25, exactly
    # representable, but this guards against float32/float64 mismatches).
    panel["date"] = panel["date"].astype(str).str.slice(0, 10)
    panel["latitude"] = panel["latitude"].round(2)
    panel["longitude"] = panel["longitude"].round(2)

    human = pd.read_parquet(args.human)
    human["latitude"] = human["latitude"].round(2)
    human["longitude"] = human["longitude"].round(2)
    panel = panel.merge(human, on=["latitude", "longitude"], how="left")
    assert panel[HUMAN].notna().all().all(), "panel rows with no human features!"

    storm = pd.read_parquet(args.storm, columns=["date", "latitude",
                                                 "longitude"] + STORM)
    storm["date"] = storm["date"].astype(str).str.slice(0, 10)
    storm["latitude"] = storm["latitude"].round(2)
    storm["longitude"] = storm["longitude"].round(2)
    panel = panel.merge(storm, on=["date", "latitude", "longitude"],
                        how="left")
    assert panel[STORM].notna().all().all(), "panel rows with no storm features!"
    print(f"Joined panel: {len(panel):,} rows, {len(FEATURES)} features, "
          f"0 missing feature values.")

    train = panel[panel["date"] <= "2023-12-31"]
    test = panel[panel["date"] >= "2024-01-01"]
    print(f"Train 2015-2023: {len(train):,} rows, "
          f"{int(train['fire_next_day'].sum()):,} fires")
    print(f"TEST 2024: {len(test):,} rows, "
          f"{int(test['fire_next_day'].sum()):,} fires (scored exactly once)")

    results, probas = [], {}
    for task, label in TASKS.items():
        y_tr = train[label].to_numpy()
        y_te = test[label].to_numpy()
        n_pos = int(y_tr.sum())
        n_neg = len(y_tr) - n_pos
        # Same balanced class weights as every other run.
        w_pos = len(y_tr) / (2 * n_pos)
        w_neg = len(y_tr) / (2 * n_neg)
        sample_weight = np.where(y_tr == 1, w_pos, w_neg)
        print(f"\n[{task}] train fires {n_pos:,}, weights "
              f"fire x{w_pos:.1f} / no-fire x{w_neg:.2f}")

        t0 = time.time()
        model = XGBClassifier(**XGB_PARAMS)
        model.fit(train[FEATURES], y_tr, sample_weight=sample_weight)
        proba = model.predict_proba(test[FEATURES])[:, 1]
        print(f"[{task}] trained + scored in {time.time() - t0:.0f}s")
        probas[task] = proba

        pr_auc = average_precision_score(y_te, proba)
        roc_auc = roc_auc_score(y_te, proba)
        thr = FIXED_THRESHOLDS[task]
        recall, precision, f1, acc, tp, fp, fn, tn = metrics_at_threshold(
            y_te, proba, thr)
        print(f"[{task}] PR-AUC {pr_auc:.3f} | ROC-AUC {roc_auc:.3f} | "
              f"FIXED threshold {thr} | recall {recall:.3f} | "
              f"precision {precision:.3f} | F1 {f1:.3f} | acc {acc:.4f} "
              f"({fn} of {tp + fn} fires missed)")
        fn_by_region(test, y_te, (proba >= thr).astype(int), f"[{task}]")
        results.append({
            "task": task, "model": "xgboost",
            "pr_auc": round(pr_auc, 3), "roc_auc": round(roc_auc, 3),
            "threshold": thr,
            "recall": round(recall, 3), "precision": round(precision, 3),
            "f1": round(f1, 3), "accuracy": round(acc, 4),
            "train_rows": len(train), "train_fires": n_pos,
            "test_rows": len(test), "test_fires": int(y_te.sum()),
        })

    # Baseline: always predict "no fire" on the any-fire task.
    y_te_any = test["fire_next_day"].to_numpy()
    results.append({
        "task": "any_fire", "model": "baseline_always_no_fire",
        "pr_auc": round(y_te_any.mean(), 3), "roc_auc": 0.5,
        "threshold": "-", "recall": 0.0, "precision": 0.0, "f1": 0.0,
        "accuracy": round(1 - y_te_any.mean(), 4),
        "train_rows": len(train),
        "train_fires": int(train["fire_next_day"].sum()),
        "test_rows": len(test), "test_fires": int(y_te_any.sum()),
    })

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.out, index=False)
    print(f"\nSaved {args.out}")

    # Union test: alarm if EITHER cause model fires, each at its own
    # FIXED 0.5 threshold (same rule as the random-forest test).
    alarm = ((probas["lightning"] >= FIXED_THRESHOLDS["lightning"])
             | (probas["human"] >= FIXED_THRESHOLDS["human"])).astype(int)
    recall, precision, f1, acc, tp, fp, fn, tn = metrics_at_threshold(
        y_te_any, alarm.astype(float), 0.5)
    # (alarm is already 0/1, so the 0.5 cut just reads it back.)
    print(f"\n[union xgboost] recall {recall:.3f} | precision {precision:.3f} "
          f"| F1 {f1:.3f} | acc {acc:.4f} "
          f"(lightning thr {FIXED_THRESHOLDS['lightning']}, "
          f"human thr {FIXED_THRESHOLDS['human']}) "
          f"({fn} of {tp + fn} fires missed)")
    fn_by_region(test, y_te_any, alarm, "[union]")
    pd.DataFrame([{
        "model": "xgboost_union", "recall": round(recall, 3),
        "precision": round(precision, 3), "f1": round(f1, 3),
        "accuracy": round(acc, 4),
        "lightning_threshold": FIXED_THRESHOLDS["lightning"],
        "human_threshold": FIXED_THRESHOLDS["human"],
        "test_rows": len(test), "test_fires": int(y_te_any.sum()),
    }]).to_csv(args.out_union, index=False)
    print(f"Saved {args.out_union}")

    if args.save_probs:
        probs = test[["date", "latitude", "longitude",
                      "fire_next_day", "fire_next_day_lightning",
                      "fire_next_day_human"]].copy()
        probs["prob_any"] = probas["any_fire"]
        probs["prob_lightning"] = probas["lightning"]
        probs["prob_human"] = probas["human"]
        probs.to_parquet(args.save_probs, index=False)
        print(f"Saved 2024 probabilities ({len(probs):,} rows) to "
              f"{args.save_probs}")

    print("\nDo NOT retrain or re-tune based on these numbers. Report "
          "them ALONGSIDE the random-forest 2024 numbers "
          "(reports/model_test2024.csv): this is the second test on "
          "2024, and D2 must show both.")


if __name__ == "__main__":
    main()
