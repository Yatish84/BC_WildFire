"""Gradient boosting (XGBoost) on the 26-feature panel — validation run.

Why this run, in plain words
----------------------------
Ranking the alarms did not fix precision, because real fires do not score
clearly higher than false alarms: only ~63% of 2024 fires scored 0.8 or
above, and the rest sit mixed in with tens of thousands of false alarms.
A stronger algorithm is the one remaining lever that needs no new data.
Published wildfire work (including ECMWF's operational SPARKY system) found
gradient boosting beats random forest on tabular data like ours, so this
run tests whether XGBoost separates fires from non-fires better than the
random forest did.

What it does
------------
Trains XGBoost on the SAME 26 features as the storm-features run, so the
comparison is apples-to-apples and only the algorithm changes:
  - 7 FWI codes, 5 lag means, latitude + longitude,
  - 4 human features (roads + population), 8 storm features (CAPE + rain).
Three tasks, like the cause-split runs: any-fire, lightning-only,
human-only, plus the union test (alarm if EITHER cause model fires).
Same time split as every validation run: train 2015-2021, validate
2022-2023. Test 2024 is NOT touched by this script.

XGBoost is NOT part of Spark MLlib, so this script runs in plain Python
(pandas + xgboost + scikit-learn). Install first, inside the project venv:
    pip install xgboost scikit-learn

Outputs
-------
reports/model_validation_gb.csv        (per-task metrics, same columns as
                                        the storm-features run)
reports/model_validation_gb_union.csv  (union test, same columns as before)

Run:  python src/models/train_models_gb.py
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

# ---------------------------------------------------------------- features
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
# Same best-F1 threshold scan as the Spark runs.
THRESHOLDS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2,
              0.3, 0.5]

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


def best_f1_threshold(y_true, proba):
    """Scan THRESHOLDS, return (threshold, recall, precision, f1, accuracy)."""
    best = None
    for thr in THRESHOLDS:
        pred = (proba >= thr).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        tn = int(((pred == 0) & (y_true == 0)).sum())
        recall = tp / (tp + fn) if tp + fn else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        acc = (tp + tn) / len(y_true)
        if best is None or f1 > best[3]:
            best = (thr, recall, precision, f1, acc)
    return best


def fn_by_region(df, y_true, pred, label=""):
    print(f"  False negatives by region {label}:")
    tmp = pd.DataFrame({"region": [region(a, b) for a, b in
                                   zip(df["latitude"], df["longitude"])],
                        "fire": y_true, "pred": pred})
    for reg, grp in tmp.groupby("region"):
        fires = int(grp["fire"].sum())
        missed = int(((grp["fire"] == 1) & (grp["pred"] == 0)).sum())
        print(f"    {reg}: {missed}/{fires} missed ({100 * missed / max(fires, 1):.1f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel",
                    default="data/processed/panel_causes_lags_2015-2024.parquet")
    ap.add_argument("--human", default="data/processed/human_features.parquet")
    ap.add_argument("--storm", default="data/processed/storm_features.parquet")
    ap.add_argument("--out", default="reports/model_validation_gb.csv")
    ap.add_argument("--out-union",
                    default="reports/model_validation_gb_union.csv")
    ap.add_argument("--save-probs", default=None,
                    help="Optional: save every validation square-day's "
                    "probabilities to this Parquet file (date, latitude, "
                    "longitude, the three fire labels, prob_any, "
                    "prob_lightning, prob_human), so the full "
                    "precision-recall curve can be drawn later and XGBoost "
                    "compared with the random forest at the SAME recall, "
                    "instead of only at each model's own best-F1 point.")
    args = ap.parse_args()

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
    # Train + validation only; 2024 is the untouched test set.
    panel = panel[panel["date"] <= "2023-12-31"].copy()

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
    storm = storm[storm["date"] <= "2023-12-31"]
    panel = panel.merge(storm, on=["date", "latitude", "longitude"],
                        how="left")
    assert panel[STORM].notna().all().all(), "panel rows with no storm features!"
    print(f"Joined panel: {len(panel):,} rows, {len(FEATURES)} features, "
          f"0 missing feature values.")

    train = panel[panel["date"] <= "2021-12-31"]
    valid = panel[(panel["date"] >= "2022-01-01")
                  & (panel["date"] <= "2023-12-31")]
    print(f"Train 2015-2021: {len(train):,} rows, "
          f"{int(train['fire_next_day'].sum()):,} fires")
    print(f"Validate 2022-2023: {len(valid):,} rows, "
          f"{int(valid['fire_next_day'].sum()):,} fires")
    print("Test 2024: NOT touched by this script.")

    results, probas, thresholds = [], {}, {}
    for task, label in TASKS.items():
        y_tr = train[label].to_numpy()
        y_va = valid[label].to_numpy()
        n_pos = int(y_tr.sum())
        n_neg = len(y_tr) - n_pos
        # Same balanced class weights as the Spark runs.
        w_pos = len(y_tr) / (2 * n_pos)
        w_neg = len(y_tr) / (2 * n_neg)
        sample_weight = np.where(y_tr == 1, w_pos, w_neg)
        print(f"\n[{task}] train fires {n_pos:,}, weights "
              f"fire x{w_pos:.1f} / no-fire x{w_neg:.2f}")

        t0 = time.time()
        model = XGBClassifier(**XGB_PARAMS)
        model.fit(train[FEATURES], y_tr, sample_weight=sample_weight)
        proba = model.predict_proba(valid[FEATURES])[:, 1]
        print(f"[{task}] trained + scored in {time.time() - t0:.0f}s")
        probas[task] = proba

        pr_auc = average_precision_score(y_va, proba)
        roc_auc = roc_auc_score(y_va, proba)
        thr, recall, precision, f1, acc = best_f1_threshold(y_va, proba)
        thresholds[task] = thr
        print(f"[{task}] PR-AUC {pr_auc:.3f} | ROC-AUC {roc_auc:.3f} | "
              f"best threshold {thr} | recall {recall:.3f} | "
              f"precision {precision:.3f} | F1 {f1:.3f} | acc {acc:.4f}")
        fn_by_region(valid, y_va, (proba >= thr).astype(int), f"[{task}]")
        results.append({
            "task": task, "model": "xgboost",
            "pr_auc": round(pr_auc, 3), "roc_auc": round(roc_auc, 3),
            "recall": round(recall, 3), "precision": round(precision, 3),
            "f1": round(f1, 3), "accuracy": round(acc, 4),
            "best_threshold": thr,
            "train_rows": len(train), "train_fires": n_pos,
            "valid_rows": len(valid), "valid_fires": int(y_va.sum()),
        })

    # Baseline: always predict "no fire" on the any-fire task.
    y_va_any = valid["fire_next_day"].to_numpy()
    base_pr = y_va_any.mean()
    results.append({
        "task": "any_fire", "model": "baseline_always_no_fire",
        "pr_auc": round(base_pr, 3), "roc_auc": 0.5,
        "recall": 0.0, "precision": 0.0, "f1": 0.0,
        "accuracy": round(1 - base_pr, 4), "best_threshold": None,
        "train_rows": len(train),
        "train_fires": int(train["fire_next_day"].sum()),
        "valid_rows": len(valid), "valid_fires": int(y_va_any.sum()),
    })

    pd.DataFrame(results).to_csv(args.out, index=False)
    print(f"\nSaved {args.out}")

    # Union test: alarm if EITHER cause model fires, each at its own
    # best-F1 threshold (same rule as the Spark cause-split runs).
    alarm = ((probas["lightning"] >= thresholds["lightning"])
             | (probas["human"] >= thresholds["human"])).astype(int)
    tp = int(((alarm == 1) & (y_va_any == 1)).sum())
    fp = int(((alarm == 1) & (y_va_any == 0)).sum())
    fn = int(((alarm == 0) & (y_va_any == 1)).sum())
    tn = int(((alarm == 0) & (y_va_any == 0)).sum())
    recall = tp / (tp + fn)
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    acc = (tp + tn) / len(y_va_any)
    print(f"\n[union xgboost] recall {recall:.3f} | precision {precision:.3f} "
          f"| F1 {f1:.3f} | acc {acc:.4f} "
          f"(lightning thr {thresholds['lightning']}, "
          f"human thr {thresholds['human']})")
    fn_by_region(valid, y_va_any, alarm, "[union]")
    pd.DataFrame([{
        "model": "xgboost_union", "recall": round(recall, 3),
        "precision": round(precision, 3), "f1": round(f1, 3),
        "accuracy": round(acc, 4),
        "lightning_threshold": thresholds["lightning"],
        "human_threshold": thresholds["human"],
        "valid_rows": len(valid), "valid_fires": int(y_va_any.sum()),
    }]).to_csv(args.out_union, index=False)
    print(f"Saved {args.out_union}")

    if args.save_probs:
        probs = valid[["date", "latitude", "longitude",
                       "fire_next_day", "fire_next_day_lightning",
                       "fire_next_day_human"]].copy()
        probs["prob_any"] = probas["any_fire"]
        probs["prob_lightning"] = probas["lightning"]
        probs["prob_human"] = probas["human"]
        probs.to_parquet(args.save_probs, index=False)
        print(f"Saved validation probabilities ({len(probs):,} rows) to "
              f"{args.save_probs}")


if __name__ == "__main__":
    main()
