"""
Build lag features: explicit "how dry has it been?" columns for the panel.

What is a lag feature, in plain words?
--------------------------------------
Right now every row only knows TODAY's weather codes. But a fire does not
care only about today -- it cares about whether the last two weeks were
hot and dry, drying the fuel out day by day. DMC and DC already carry
some of that memory (they are slow codes), but the model never sees the
actual history -- it only sees today's snapshot.

A lag feature writes that history into the row, as a new column. For
example, for a square on 18 August:
    FWI_mean_7d = average FWI over 11-18 August (today + past 6 days)
    FWI_mean_14d = average FWI over 5-18 August
    FWI_mean_3d = average FWI over 16-18 August
    DMC_mean_7d, DC_mean_7d = same idea for the two slow drought codes.

New columns added (5 in total):
    FWI_mean_3d, FWI_mean_7d, FWI_mean_14d, DMC_mean_7d, DC_mean_7d

Why these five? FWI is the headline code, so it gets three windows
(short/medium/long memory). DMC and DC are the slow drought codes, so
they get the 7-day window -- the one most likely to add something they
do not already encode. We do NOT lag all seven codes: that would add
21 near-duplicate columns and mostly noise.

The leakage rule (important)
----------------------------
A lag window may only look BACKWARDS: today and earlier days, never
tomorrow. The label is "fire tomorrow", so using tomorrow's weather as
a feature would be cheating. Every window here ends on the row's own
date (rowsBetween(-N, 0)).

The winter-gap rule (also important)
------------------------------------
The panel only covers Apr-Oct each year. If we averaged over the
previous 14 rows blindly, 1 April 2016 would pull in rows from
October 2015 -- five months earlier, across the winter. That would be
nonsense. So the window is partitioned by (latitude, longitude, YEAR):
each fire season is treated on its own. Early April rows therefore
average over fewer days (e.g. 1 April has only itself in its 3-day
window) -- that is honest, and it only affects the first two weeks of
each season.

How to run (from the project root, in the .bcwild_venv environment)
-------------------------------------------------------------------
    python src/features/build_lag_features.py

Reads data/processed/panel_2015-2024.parquet, writes
data/processed/panel_lags_2015-2024.parquet (same rows, 5 extra columns).
It does not change the original panel.
"""

from pathlib import Path

from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import avg, col, year

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "processed" / "panel_2015-2024.parquet"
OUT = ROOT / "data" / "processed" / "panel_lags_2015-2024.parquet"

# (new column name, source code, window length in days)
LAGS = [
    ("FWI_mean_3d", "FWI", 3),
    ("FWI_mean_7d", "FWI", 7),
    ("FWI_mean_14d", "FWI", 14),
    ("DMC_mean_7d", "DMC", 7),
    ("DC_mean_7d", "DC", 7),
]


def main() -> None:
    spark = (
        SparkSession.builder.appName("BC_WildFire lag features")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    panel = spark.read.parquet(str(PANEL))
    panel = panel.withColumn("year", year(col("date")))
    n_in = panel.count()
    print(f"Panel in: {n_in:,} rows")

    # Window: same square, same fire season, ordered by date, looking
    # back N-1 rows plus today. Never looks forward.
    for new_col, source, days in LAGS:
        window = (
            Window.partitionBy("latitude", "longitude", "year")
            .orderBy("date")
            .rowsBetween(-(days - 1), 0)
        )
        panel = panel.withColumn(new_col, avg(col(source)).over(window))
        print(f"  Added {new_col} = {days}-day mean of {source}")

    panel = panel.drop("year")
    n_missing = panel.filter(
        col("FWI_mean_3d").isNull()
        | col("FWI_mean_7d").isNull()
        | col("FWI_mean_14d").isNull()
        | col("DMC_mean_7d").isNull()
        | col("DC_mean_7d").isNull()
    ).count()
    print(f"Rows with any lag missing: {n_missing:,} (should be 0 -- early "
          f"season rows average over the days they have)")
    panel.write.mode("overwrite").parquet(str(OUT))
    print(f"Wrote {OUT} ({panel.count():,} rows, "
          f"{len(panel.columns)} columns)")
    spark.stop()


if __name__ == "__main__":
    main()
