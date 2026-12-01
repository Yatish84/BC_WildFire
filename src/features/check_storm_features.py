#!/usr/bin/env python3
"""
Check whether the storm-proxy features separate lightning fires from the rest.

WHAT THIS DOES (plain words)
-----------------------------
Before we spend a retraining run on the new storm features, we ask the same
question we asked for roads and population: do lightning-fire square-days
actually look stormier than other square-days?

It joins the storm features onto the cause-labelled panel, keeps validation
2022–2023 only, and compares the 8 storm features across three groups:
lightning-fire square-days, human-fire square-days, and no-fire square-days.
Square-days that had BOTH a lightning and a human fire are counted and left
out of the comparison, so they cannot blur it.

The two questions that matter:
  1. Do lightning-fire square-days show higher storm activity in the last
     14 days than no-fire square-days? (If not, the features carry no signal.)
  2. Do they show higher storm activity than HUMAN-fire square-days? (If the
     storm features are high before both kinds of fire, they are just a
     "hot dry weather" proxy, not a lightning signal.)

If question 1 is clearly yes and question 2 is at least partly yes, the run
condition for retraining is met — the same bar the human features passed.

USAGE
-----
  python src/features/check_storm_features.py
"""

import pandas as pd

PANEL = "data/processed/panel_causes_lags_2015-2024.parquet"
STORM = "data/processed/storm_features.parquet"

FEATURES = [
    "cape_max_1d", "cape_max_7d", "cape_max_14d",
    "cp_mm_1d", "cp_sum_7d", "cp_sum_14d",
    "cape_days_above_500_14d", "cp_days_above_1mm_14d",
]


def main():
    panel = pd.read_parquet(PANEL, columns=[
        "date", "latitude", "longitude",
        "fire_next_day_lightning", "fire_next_day_human"])
    storm = pd.read_parquet(STORM)
    merged = panel.merge(storm, on=["date", "latitude", "longitude"],
                         how="left", indicator=True)
    missing = (merged["_merge"] == "left_only").sum()
    print(f"Panel rows: {len(panel):,} — rows with no storm feature: {missing:,}")
    if missing:
        print("ERROR: some panel rows found no storm feature. "
              "Check that build_storm_features.py covered every panel date.")
        return 1
    merged = merged.drop(columns=["_merge"])

    valid = merged[merged["date"].str.startswith(("2022", "2023"))].copy()
    print(f"Validation 2022–2023: {len(valid):,} square-days")

    both = ((valid["fire_next_day_lightning"] == 1)
            & (valid["fire_next_day_human"] == 1)).sum()
    print(f"Square-days with BOTH a lightning and a human fire: {both} "
          f"(excluded from the comparison below)")

    valid["group"] = "no fire"
    valid.loc[valid["fire_next_day_lightning"] == 1, "group"] = "lightning"
    valid.loc[valid["fire_next_day_human"] == 1, "group"] = "human"
    valid.loc[(valid["fire_next_day_lightning"] == 1)
              & (valid["fire_next_day_human"] == 1), "group"] = "both"
    compare = valid[valid["group"] != "both"]

    print("\nMedian (mean) of each storm feature, by group:")
    summary = (compare.groupby("group")[FEATURES]
               .agg(["median", "mean"]).round(2))
    print(summary.to_string())
    print("\nCounts:", compare["group"].value_counts().to_dict())

    # The headline test, in plain words: how often was the last fortnight
    # stormy before each kind of square-day?
    print("\nShare of square-days with a stormy last 14 days "
          "(max CAPE over 500 J/kg):")
    for group in ["lightning", "human", "no fire"]:
        sub = compare[compare["group"] == group]
        share = (sub["cape_max_14d"] > 500).mean() * 100
        print(f"  {group}: {share:.1f}%")
    print("Share of square-days with at least one storm day in the last "
          "14 days (over 1 mm convective rain):")
    for group in ["lightning", "human", "no fire"]:
        sub = compare[compare["group"] == group]
        share = (sub["cp_days_above_1mm_14d"] >= 1).mean() * 100
        print(f"  {group}: {share:.1f}%")

    print("\nHow to read this:")
    print("  - If the lightning medians are clearly above the no-fire medians,")
    print("    the storm features carry a real signal: retrain.")
    print("  - If lightning and human look the same, the features are only")
    print("    picking up hot dry weather, not lightning: do not retrain on")
    print("    these alone — the ECCC strike data would still be the answer.")


if __name__ == "__main__":
    main()
