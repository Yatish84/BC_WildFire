"""
Check: is there a FIRMS (NASA satellite hotspot) signal in the days BEFORE
a fire starts in the same square?

The question behind this test
------------------------------
Our model predicts whether a fire will START tomorrow in a 0.25-degree
square, using the weather (FWI codes) up to today. Bhupinder sent NASA
FIRMS files -- satellite detections of heat (hotspots). The idea to test:
for a square where we KNOW a fire started on day T (from NFDB), what did
FIRMS see in that same square on the days before T? If there is a pattern
-- e.g. detections building up for days before the fire -- that could be
a new feature for the model.

Why it might NOT work (the hypothesis being tested)
---------------------------------------------------
A wildfire does not warm up slowly before it ignites; it ignites suddenly
from lightning or a spark. So FIRMS should show roughly nothing in the
same square on days T-7 .. T-1, then a jump on day T and after, while the
fire is burning. If that is what the table shows, FIRMS in the same square
cannot help predict tomorrow's starts -- and using it as a feature would
be leakage (it would only "predict" fires that are already burning).

What this script does
---------------------
1. Reads the NFDB fire list (data/raw/NFDB_point_*.txt), keeps BC-agency
   fires, fire season Apr-Oct, 2017-2024 (the MODIS archive starts in
   Jan 2017, so there is no FIRMS data for 2015-2016). Collapses fires to
   one row per square-day (same rounding rule as build_panel.py: nearest
   0.25-degree grid point).
2. Reads the MODIS FIRMS archive
   (data/external/firms/fire_archive_M-C61_840480.csv), rounds each
   detection to the nearest 0.25-degree square, counts detections per
   square-day.
3. For every fire square-day, looks up the FIRMS count in the SAME square
   on each day from 7 days before to 3 days after the fire's report date
   (offset -7 .. +3) and averages over all fires. Also reports the share
   of fires with at least one detection on each offset day.
4. Also finds, for each fire, the FIRST FIRMS detection in its square
   within that window, and shows how many days before/after the NFDB
   report date it was. If the first detection is often 1-2 days BEFORE
   the report date, NFDB's report date lags the true start -- that would
   be a label-correction finding, not a feature.

How to run (from the project root, in the .bcwild_venv environment)
-------------------------------------------------------------------
    python src/data/check_firms_before_fire.py

It prints the table and saves it to reports/firms_before_fire.csv.
It reads only -- it does not change any data file.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
FIRMS = ROOT / "data" / "external" / "firms" / "fire_archive_M-C61_840480.csv"
OUT = ROOT / "reports" / "firms_before_fire.csv"

OFFSETS = list(range(-7, 4))  # -7 .. +3 days relative to the fire's date


def nearest_grid(series: pd.Series) -> pd.Series:
    """Round a latitude/longitude to the nearest 0.25-degree grid point.

    Same rule as build_panel.py: the grid point is the centre of its square.
    """
    return (series * 4).round() / 4


def main() -> None:
    # --- 1. NFDB fires: one row per square-day -------------------------
    nfdb_files = sorted(RAW.glob("NFDB_point_*.txt"))
    if not nfdb_files:
        raise SystemExit(f"No NFDB file found in {RAW} (expected NFDB_point_*.txt)")
    fires = pd.read_csv(
        nfdb_files[0],
        usecols=["SRC_AGENCY", "LATITUDE", "LONGITUDE", "REP_DATE"],
    )
    fires = fires[fires["SRC_AGENCY"] == "BC"].dropna(subset=["REP_DATE"])
    fires["date"] = pd.to_datetime(fires["REP_DATE"])
    fires = fires[fires["date"].dt.year.between(2017, 2024)]
    fires = fires[fires["date"].dt.month.between(4, 10)]  # fire season
    fires["lat_r"] = nearest_grid(fires["LATITUDE"])
    fires["lon_r"] = nearest_grid(fires["LONGITUDE"])
    # One row per square-day: several NFDB rows can share a square and date.
    fire_days = (
        fires[["date", "lat_r", "lon_r"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    print(f"NFDB: {len(fire_days):,} distinct BC fire square-days, "
          f"Apr-Oct 2017-2024")

    # --- 2. FIRMS MODIS detections: count per square-day ---------------
    if not FIRMS.exists():
        raise SystemExit(f"Missing FIRMS file: {FIRMS}")
    firms = pd.read_csv(
        FIRMS,
        usecols=["latitude", "longitude", "acq_date"],
        parse_dates=["acq_date"],
    )
    firms["lat_r"] = nearest_grid(firms["latitude"])
    firms["lon_r"] = nearest_grid(firms["longitude"])
    counts = (
        firms.groupby(["acq_date", "lat_r", "lon_r"])
        .size()
        .rename("n_detections")
        .reset_index()
        .rename(columns={"acq_date": "date"})
    )
    print(f"FIRMS MODIS: {len(firms):,} detections -> "
          f"{len(counts):,} distinct square-days")

    # --- 3. Detections per offset day, averaged over all fires --------
    rows = []
    for offset in OFFSETS:
        shifted = fire_days.copy()
        shifted["date"] = shifted["date"] + pd.Timedelta(days=offset)
        merged = shifted.merge(counts, on=["date", "lat_r", "lon_r"], how="left")
        n = merged["n_detections"].fillna(0)
        rows.append(
            {
                "offset_days": offset,
                "mean_detections": round(n.mean(), 3),
                "pct_fires_with_detection": round((n > 0).mean() * 100, 1),
            }
        )
    table = pd.DataFrame(rows)
    print()
    print("Mean FIRMS detections in the SAME square, by days from the fire:")
    print("(offset 0 = the fire's NFDB report date; negative = before it)")
    print(table.to_string(index=False))

    # --- 4. When was the FIRST detection in the square? ---------------
    # For each fire, the earliest FIRMS date in its square in [-7, +3].
    firsts = []
    lookup = counts.set_index(["date", "lat_r", "lon_r"])["n_detections"]
    for _, f in fire_days.iterrows():
        found = None
        for offset in OFFSETS:
            key = (f["date"] + pd.Timedelta(days=offset), f["lat_r"], f["lon_r"])
            if key in lookup.index:
                found = offset
                break
        firsts.append(found)
    first = pd.Series(firsts)
    print()
    print("First FIRMS detection in the square, relative to the NFDB date:")
    print("(negative = FIRMS saw heat BEFORE the reported date)")
    print(first.value_counts(dropna=False).sort_index().to_string())
    print(f"Share of fires with NO FIRMS detection in [-7, +3] days: "
          f"{first.isna().mean() * 100:.1f}%")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    print(f"\nSaved table to {OUT}")


if __name__ == "__main__":
    main()
