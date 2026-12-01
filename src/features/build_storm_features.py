#!/usr/bin/env python3
"""
Build storm-proxy features from the ERA5 downloads (CAPE + convective rain).

WHAT THIS DOES (plain words)
-----------------------------
Takes the hourly ERA5 files downloaded by src/data/download_era5_storm.py and
turns them into one row per square-day with 8 storm features:

  Daily values (today):
    cape_max_1d   — the day's highest CAPE (thunderstorm fuel, J/kg)
    cp_mm_1d      — the day's convective rain, in mm (rain from thunderstorms)

  Lookback values (a strike can smoulder for days before the fire flares up,
  so we look back 7 and 14 days — BoLtFire shows half of lightning fires flare
  up more than 4 days after the strike, and all of them within 14 days):
    cape_max_7d / cape_max_14d    — highest CAPE in the last 7 / 14 days
    cp_sum_7d / cp_sum_14d        — total convective rain in the last 7 / 14 days
    cape_days_above_500_14d       — days in the last 14 with CAPE over 500 J/kg
                                    (500 J/kg is a standard "storms possible"
                                    threshold)
    cp_days_above_1mm_14d         — days in the last 14 with over 1 mm of
                                    convective rain (i.e. storm days)

Windows never cross the winter gap: they are computed separately within each
year, exactly like the FWI lag features. CAPE is aggregated to a daily MAX
(the day's peak instability); convective precipitation is a daily SUM.

INPUTS
------
  data/raw/era5/era5_cape_YYYY.nc and era5_cp_YYYY.nc, 2015–2024
  (downloaded by src/data/download_era5_storm.py)

OUTPUTS
-------
  data/interim/storm_daily_2015-2024.parquet  — daily CAPE max + convective
                                                rain per square-day
  data/processed/storm_features.parquet       — the 8 features above, keyed by
                                                (date, latitude, longitude),
                                                ready to join onto the panel

USAGE
-----
  python src/features/build_storm_features.py
"""

import sys
from pathlib import Path

import pandas as pd
import xarray as xr

YEARS = list(range(2015, 2025))
RAW_DIR = Path("data/raw/era5")
# BC box, same as the panel.
LAT_MIN, LAT_MAX = 48.0, 60.0
LON_MIN, LON_MAX = -139.0, -114.0


def load_daily(var_file_pattern, value_name, agg):
    """Load one variable's yearly files and aggregate hourly -> daily.

    agg is "max" (CAPE: the day's peak) or "sum" (convective rain: the day's
    total). Returns a DataFrame with date, latitude, longitude, value_name.
    One year is processed at a time so memory stays small.
    """
    frames = []
    for year in YEARS:
        path = RAW_DIR / var_file_pattern.format(year=year)
        if not path.exists():
            print(f"ERROR: missing {path}")
            print("Run src/data/download_era5_storm.py first.")
            sys.exit(1)
        ds = xr.open_dataset(path)
        # CDS names the time axis "valid_time", not "time" — rename it so the
        # daily resample below can find it.
        if "valid_time" in ds.coords:
            ds = ds.rename({"valid_time": "time"})
        # CDS files can also carry an "expver" dimension (1 = final ERA5,
        # 5 = preliminary ERA5T). Our years are all final data, so keep
        # version 1 when the dimension exists.
        if "expver" in ds.dims:
            ds = ds.sel(expver=1)
        var = list(ds.data_vars)[0]  # one variable per file
        da = ds[var]
        # ERA5 longitudes run 0..360; convert to -180..180 and take the BC box.
        da = da.assign_coords(longitude=((da.longitude + 180) % 360) - 180)
        da = da.sel(latitude=slice(LAT_MAX, LAT_MIN),
                    longitude=slice(LON_MIN, LON_MAX))
        if agg == "max":
            daily = da.resample(time="1D").max()
        else:
            daily = da.resample(time="1D").sum()
        df = (daily.to_dataframe(name=value_name)
              .reset_index()
              .rename(columns={"time": "date", "latitude": "latitude",
                               "longitude": "longitude"}))
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        # Round so the coordinates match the panel grid exactly (0.25 steps).
        df["latitude"] = df["latitude"].round(2)
        df["longitude"] = df["longitude"].round(2)
        frames.append(df[["date", "latitude", "longitude", value_name]])
        print(f"  {path.name}: {len(frames[-1]):,} square-days")
        ds.close()
    return pd.concat(frames, ignore_index=True)


def main():
    daily_path = Path("data/interim/storm_daily_2015-2024.parquet")
    if daily_path.exists():
        # Re-run after a crash: the daily table is already built, so load it
        # instead of re-reading all 20 NetCDF files.
        print(f"Loading existing {daily_path} (skip the NetCDF step) ...")
        daily = pd.read_parquet(daily_path)
        print(f"Daily storm table: {len(daily):,} rows, "
              f"{daily['date'].min()} to {daily['date'].max()}")
    else:
        print("Loading CAPE (daily max) ...")
        cape = load_daily("era5_cape_{year}.nc", "cape_max_1d", "max")
        print("Loading convective precipitation (daily sum) ...")
        cp = load_daily("era5_cp_{year}.nc", "cp_mm_1d", "sum")
        # ERA5 stores precipitation in metres; work in millimetres from here on.
        cp["cp_mm_1d"] = cp["cp_mm_1d"] * 1000.0

        daily = cape.merge(cp, on=["date", "latitude", "longitude"], how="inner")
        print(f"Daily storm table: {len(daily):,} rows, "
              f"{daily['latitude'].nunique() * daily['longitude'].nunique():,} grid cells, "
              f"{daily['date'].min()} to {daily['date'].max()}")
        missing = daily[["cape_max_1d", "cp_mm_1d"]].isna().sum().sum()
        print(f"Missing values in the daily table: {missing}")
        Path("data/interim").mkdir(parents=True, exist_ok=True)
        daily.to_parquet(daily_path, index=False)
        print(f"Wrote {daily_path}")

    from pyspark.sql import SparkSession, Window
    import pyspark.sql.functions as F

    # The daily table is 12.1M rows — about 2.6x the panel the same window
    # step handled before. Spark's default memory is only 1 GB and the
    # window sort runs out of heap, so give it 4 GB. (In local mode the
    # driver memory is what the work runs in.)
    spark = (SparkSession.builder
             .appName("storm-features")
             .master("local[*]")
             .config("spark.driver.memory", "4g")
             .config("spark.executor.memory", "4g")
             .getOrCreate())
    sdf = spark.createDataFrame(daily)
    sdf = sdf.withColumn("year", F.year(F.to_date("date")))
    # Windows look backwards only, within one year, so they never cross the
    # winter gap — the same rule as the FWI lag features.
    w7 = (Window.partitionBy("latitude", "longitude", "year")
          .orderBy("date").rowsBetween(-6, 0))
    w14 = (Window.partitionBy("latitude", "longitude", "year")
           .orderBy("date").rowsBetween(-13, 0))
    features = (
        sdf
        .withColumn("cape_max_7d", F.max("cape_max_1d").over(w7))
        .withColumn("cape_max_14d", F.max("cape_max_1d").over(w14))
        .withColumn("cp_sum_7d", F.sum("cp_mm_1d").over(w7))
        .withColumn("cp_sum_14d", F.sum("cp_mm_1d").over(w14))
        .withColumn("cape_days_above_500_14d",
                    F.sum(F.when(F.col("cape_max_1d") > 500, 1)
                          .otherwise(0)).over(w14))
        .withColumn("cp_days_above_1mm_14d",
                    F.sum(F.when(F.col("cp_mm_1d") > 1.0, 1)
                          .otherwise(0)).over(w14))
        .drop("year")
    )
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    features.write.mode("overwrite").parquet("data/processed/storm_features.parquet")
    n = features.count()
    print(f"Wrote data/processed/storm_features.parquet: {n:,} rows")
    print("Columns: date, latitude, longitude, cape_max_1d, cp_mm_1d, "
          "cape_max_7d, cape_max_14d, cp_sum_7d, cp_sum_14d, "
          "cape_days_above_500_14d, cp_days_above_1mm_14d")
    print("Next step: python src/features/check_storm_features.py")
    spark.stop()


if __name__ == "__main__":
    main()
