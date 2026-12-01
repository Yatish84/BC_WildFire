"""Step 4a — Scaling experiment, Pandas side.
Big Data wildfire project (CSCI 6686).

In plain words, what this is:
  The companion to src/models/scaling_experiment_spark.py. It does
  the exact same experiment on a single machine with Pandas +
  scikit-learn: train the random forest (50 trees, depth 8, seed 42)
  on 25%, then 50%, then 100% of the training set, time each run,
  and score on the full validation set (2022-2023). The two CSVs
  together make the report's scaling table and chart: time against
  data size, Spark vs Pandas.

What stays the same across every run (the fair fight):
  - Same model: random forest, 50 trees, maxDepth 8, seed 42.
  - Same 26 features as the storm-features run (Run 7).
  - Same split: train 2015-2021, validate 2022-2023, test 2024
    is NOT touched — the scaling experiment never needs it.
  - Same class weights, recomputed on the training rows actually
    used at each fraction, passed to scikit-learn as sample_weight
    (the exact equivalent of Spark's weight column).
  - Same machine, all cores: scikit-learn runs with n_jobs=-1,
    just as Spark runs on local[*]. Both engines get the whole
    machine, so the comparison is engine vs engine.

What changes:
  - Only the fraction of the training set: 25% (~808k rows),
    50% (~1.6M rows), 100% (3,232,767 rows). Random samples with
    a fixed seed (42), so the experiment is repeatable. Note:
    Spark's random sample and Pandas' random sample use different
    random-number generators, so the two engines do NOT train on
    the identical rows at 25% and 50% — they train on the
    same-sized random sample of the same population. That is fine:
    the point is the size, not the identical rows.

Two honest caveats, stated before the run:
  - scikit-learn's random forest and Spark MLlib's random forest
    are the same algorithm family but not the identical
    implementation (different splitting and tie-breaking), so small
    differences in PR-AUC/recall between engines are expected.
    The comparison is about TIME scaling first; quality second.
  - The full panel in Pandas is about 4.67M rows x 26 features,
    roughly 1 GB in memory, plus the forest itself. The join with
    the storm table (12.1M rows) is the slow part — a few minutes.
    If the machine runs out of memory, close other apps and run
    again; the script loads the data once and reuses it for all
    three fractions.

What it measures, per fraction:
  - fit_seconds: wall-clock time to train the forest.
  - score_seconds: wall-clock time to score all 951,700
    validation square-days.
  - Validation PR-AUC (scikit-learn average precision — note it
    is not method-identical to Spark's areaUnderPR, so gaps
    smaller than ~0.001-0.002 are noise), ROC-AUC, and
    recall/precision/F1 at the best-F1 threshold (same scan as
    the modelling runs).

What it needs (all already built):
  - data/processed/panel_causes_lags_2015-2024.parquet
  - data/processed/human_features.parquet
  - data/processed/storm_features.parquet
  If any file is missing, the script stops with a clear message.

How to run (from the project root, in the .bcwild_venv environment)
-------------------------------------------------------------------
    python src/models/scaling_experiment_pandas.py

Expect the three runs to take roughly 10-30 minutes in total,
most of it the 100% fit. The 25% and 50% runs are quick.

Output:
  - reports/scaling_pandas.csv — one row per fraction, same
    columns as reports/scaling_spark.csv, so the two files can
    be read side by side.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "processed" / "panel_causes_lags_2015-2024.parquet"
HUMAN_FEATURES = ROOT / "data" / "processed" / "human_features.parquet"
STORM_FEATURES = ROOT / "data" / "processed" / "storm_features.parquet"
OUT = ROOT / "reports" / "scaling_pandas.csv"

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
THRESHOLDS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5]


def best_threshold(y_true: np.ndarray, prob: np.ndarray) -> dict:
    """Scan thresholds on validation probabilities, pick the best F1."""
    best = {"threshold": 0.0, "f1": -1.0}
    for t in THRESHOLDS:
        pred = (prob >= t).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        tn = int(((pred == 0) & (y_true == 0)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best["f1"]:
            best = {
                "threshold": t,
                "f1": round(f1, 3),
                "recall": round(recall, 3),
                "precision": round(precision, 3),
                "accuracy": round((tp + tn) / len(y_true), 4),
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
    args = parser.parse_args()
    fractions = [float(f) for f in args.fractions.split(",")]

    for path, what in [(args.panel, "panel"), (args.features, "human features"),
                       (args.storm_features, "storm features")]:
        if not Path(path).exists():
            raise SystemExit(f"Missing {what} file: {path}")

    print("Loading panel ...")
    panel = pd.read_parquet(args.panel)
    if LABEL not in panel.columns:
        raise SystemExit(f"Panel has no {LABEL} column -- expected {args.panel}")
    print(f"  Panel: {len(panel):,} rows")
    print("Joining human features (by square) ...")
    feats = pd.read_parquet(args.features)
    panel = panel.merge(feats, on=["latitude", "longitude"], how="left")
    if panel["dist_road_km"].isna().any():
        raise SystemExit("Panel rows found no human-feature row -- "
                         "re-run src/features/build_human_features.py.")
    print("Joining storm features (by square-day) -- the slow part ...")
    storm = pd.read_parquet(args.storm_features)
    panel = panel.merge(storm, on=["date", "latitude", "longitude"], how="left")
    if panel["cape_max_1d"].isna().any():
        raise SystemExit("Panel rows found no storm-feature row -- "
                         "re-run src/features/build_storm_features.py.")
    print(f"Joined features onto the panel: {len(FEATURES)} features, "
          f"no missing squares.")

    panel["year"] = panel["date"].str.slice(0, 4).astype(int)
    train_all = panel[panel["year"] <= 2021]
    valid_all = panel[(panel["year"] >= 2022) & (panel["year"] <= 2023)]
    print(f"Train 2015-2021: {len(train_all):,} rows; validate 2022-2023: "
          f"{len(valid_all):,} rows (test 2024 is NOT touched by this script)")
    X_valid = valid_all[FEATURES].to_numpy()
    y_valid = valid_all[LABEL].to_numpy()

    rows = []
    for frac in fractions:
        if frac >= 1.0:
            train = train_all
        else:
            train = train_all.sample(frac=frac, random_state=SEED)
        n_train = len(train)
        n_pos = int(train[LABEL].sum())
        n_neg = n_train - n_pos
        w_pos = n_train / (2 * n_pos)
        w_neg = n_train / (2 * n_neg)
        print(f"\n=== Fraction {frac}: train {n_train:,} rows, "
              f"{n_pos:,} fires; weights fire x{w_pos:.1f}, "
              f"non-fire x{w_neg:.2f} ===")
        X_train = train[FEATURES].to_numpy()
        y_train = train[LABEL].to_numpy()
        sample_weight = np.where(y_train == 1, w_pos, w_neg)
        rf = RandomForestClassifier(
            n_estimators=50, max_depth=8, random_state=SEED, n_jobs=-1)
        t0 = time.perf_counter()
        rf.fit(X_train, y_train, sample_weight=sample_weight)
        fit_seconds = time.perf_counter() - t0
        print(f"  Fit took {fit_seconds:.1f} seconds")
        t0 = time.perf_counter()
        prob = rf.predict_proba(X_valid)[:, 1]
        score_seconds = time.perf_counter() - t0
        print(f"  Scoring validation took {score_seconds:.1f} seconds")
        pr_auc = average_precision_score(y_valid, prob)
        roc_auc = roc_auc_score(y_valid, prob)
        bt = best_threshold(y_valid, prob)
        print(f"  PR-AUC {pr_auc:.3f}  ROC-AUC {roc_auc:.3f}  "
              f"best threshold {bt['threshold']}: recall {bt['recall']}, "
              f"precision {bt['precision']}, F1 {bt['f1']}")
        rows.append({
            "engine": "pandas", "model": "random_forest",
            "fraction": frac, "train_rows": n_train,
            "train_fires": n_pos, "valid_rows": len(valid_all),
            "fit_seconds": round(fit_seconds, 1),
            "score_seconds": round(score_seconds, 1),
            "total_seconds": round(fit_seconds + score_seconds, 1),
            "pr_auc": round(pr_auc, 3), "roc_auc": round(roc_auc, 3),
            "threshold": bt["threshold"], "recall": bt["recall"],
            "precision": bt["precision"], "f1": bt["f1"],
            "accuracy": bt["accuracy"],
        })
        del X_train, y_train, sample_weight

    table = pd.DataFrame(rows)
    print("\n=== Scaling results, Pandas ===")
    print(table.to_string(index=False))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"\nSaved {args.out}")
    print("Compare with reports/scaling_spark.csv: time against data size, "
          "Spark vs Pandas. Note the PR-AUC methods differ slightly "
          "(scikit-learn average precision vs Spark areaUnderPR), so gaps "
          "under ~0.002 are noise.")


if __name__ == "__main__":
    main()
