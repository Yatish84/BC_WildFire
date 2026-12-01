"""
Check whether the human-ignition features actually separate the causes —
BEFORE spending a training run on them. Big Data wildfire project (CSCI 6686).

In plain words: take the square-days from the cause-labelled panel and
ask a simple question for each group — square-days before a human fire,
square-days before a lightning fire, and square-days before no fire at all:
how close is the nearest road, how much road is in the square, and how
many people live there?

What the answer tells us:
  - If human-fire squares sit much closer to roads and people than
    lightning-fire squares do, the new features carry real cause signal
    and retraining with them is worth it.
  - If the two fire groups look the same on these features, the features
    do not separate the causes — we learn that in seconds, instead of
    after a long training run.

One honest note: a square-day can hold BOTH a human fire and a lightning
fire (two fires starting in the same square on the same day). Those rows
are counted separately below and left out of the human-vs-lightning
comparison, so neither group is contaminated by the other.

Run from the project folder on your Mac, after build_human_features.py:
    python src/features/check_human_features.py

Prerequisites: data/processed/panel_causes_lags_2015-2024.parquet
(from add_cause_labels.py) and data/processed/human_features.parquet
(from build_human_features.py). Only the validation years 2022-2023 are
compared, so the check matches the numbers the models are judged on.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

FEATURES = ["dist_road_km", "road_km_in_square", "population", "pop_3x3"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", default="data/processed/panel_causes_lags_2015-2024.parquet",
                        help="Cause-labelled panel (lag version)")
    parser.add_argument("--features", default="data/processed/human_features.parquet",
                        help="Per-square human features from build_human_features.py")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    panel_path = repo_root / args.panel
    features_path = repo_root / args.features
    for path, what in [(panel_path, "cause-labelled panel"), (features_path, "human features")]:
        if not path.exists():
            print(f"MISSING {what}: {path}")
            print("Run src/features/build_human_features.py first.")
            sys.exit(1)

    panel = pd.read_parquet(
        panel_path,
        columns=["date", "latitude", "longitude",
                 "fire_next_day_lightning", "fire_next_day_human"],
    )
    feats = pd.read_parquet(features_path)
    merged = panel.merge(feats, on=["latitude", "longitude"], how="left")
    if merged[FEATURES].isna().any().any():
        n_missing = merged["dist_road_km"].isna().sum()
        print(f"WARNING: {n_missing} panel rows found no feature row "
              f"(squares outside the feature table). They are dropped here.")
        merged = merged.dropna(subset=FEATURES)

    # Validation years only — the same years the models are judged on.
    merged["year"] = merged["date"].str.slice(0, 4).astype(int)
    valid = merged[merged["year"].isin([2022, 2023])].copy()
    print(f"validation square-days 2022-2023: {len(valid):,}")

    human = valid["fire_next_day_human"] == 1
    lightning = valid["fire_next_day_lightning"] == 1
    both = human & lightning
    print(f"  human-fire square-days: {int(human.sum())} "
          f"({int(both.sum())} of them also had a lightning fire — excluded below)")
    print(f"  lightning-fire square-days: {int(lightning.sum())}")
    print(f"  no-fire square-days: {int((~human & ~lightning).sum())}")

    groups = {
        "human fire next day": valid[human & ~lightning],
        "lightning fire next day": valid[lightning & ~human],
        "no fire next day": valid[~human & ~lightning],
    }
    print("\nMedian (mean) of each feature, by group:")
    print(f"{'feature':<20} {'human':>22} {'lightning':>22} {'no fire':>22}")
    for feat in FEATURES:
        row = []
        for name, g in groups.items():
            row.append(f"{g[feat].median():,.2f} ({g[feat].mean():,.2f})")
        print(f"{feat:<20} {row[0]:>22} {row[1]:>22} {row[2]:>22}")

    h, l = groups["human fire next day"], groups["lightning fire next day"]
    print("\nHuman vs lightning, in plain words:")
    print(f"  median distance to nearest road: human {h['dist_road_km'].median():.2f} km, "
          f"lightning {l['dist_road_km'].median():.2f} km")
    print(f"  median people in the square: human {h['population'].median():,.0f}, "
          f"lightning {l['population'].median():,.0f}")
    print(f"  share of squares within 1 km of a road: human "
          f"{(h['dist_road_km'] <= 1).mean() * 100:.0f}%, lightning "
          f"{(l['dist_road_km'] <= 1).mean() * 100:.0f}%")
    print("\nIf the human numbers are clearly closer to roads/people than the")
    print("lightning numbers, retrain with the new features. If they look the")
    print("same, the features do not separate the causes — say so in the report.")


if __name__ == "__main__":
    main()
