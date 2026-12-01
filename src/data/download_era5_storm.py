#!/usr/bin/env python3
"""
Download ERA5 storm-proxy data (CAPE + convective precipitation) for BC.

WHAT THIS IS FOR (plain words)
-------------------------------
Lightning fires need two things: a storm, and dry fuel. Our model already has
the fuel side (the FWI codes). It has no storm side at all — that is why the
lightning model barely moved when we added roads and population. This script
downloads the two ERA5 variables that say "a thunderstorm happened here":

  * CAPE (convective available potential energy) — how unstable the air was.
    High CAPE = the atmosphere was ready to build a thunderstorm.
  * Convective precipitation — rain that fell from thunderstorms. Rain from a
    storm is evidence a storm actually passed over that square.

Both come from the Copernicus Climate Data Store (CDS), dataset
"reanalysis-era5-single-levels", hourly, on the same 0.25-degree grid as our
FWI data. We download March–October, 2015–2024. March is included so the
14-day lookback windows still work for early-April square-days (a lightning
strike can smoulder for days before the fire flares up — see BoLtFire).

WHAT YOU NEED BEFORE RUNNING IT
--------------------------------
A free CDS account and an API key — the FWI data came from Borealis with no
account, this one is different:
  1. Create a free account at https://cds.climate.copernicus.eu/
     (it uses an ECMWF account — register with your name, email, country
     and sector, then confirm your email).
  2. Log in and open your profile page:
     https://cds.climate.copernicus.eu/profile
     It shows your Personal Access Token under "API key".
  3. Create a file called ~/.cdsapirc with the two lines exactly as your
     profile page shows them, e.g.:
         url: https://cds.climate.copernicus.eu/api
         key: <your-personal-access-token>
     (New accounts get a token-only key — there is no UID field any more.)
  4. Accept the licence for the ERA5 dataset once, on its CDS download page:
     https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels
     Until you do, the API refuses the request even with a valid key.
  5. pip install cdsapi   (needs cdsapi 0.7.7 or later; or add cdsapi to
     requirements.txt first)

WHAT IT DOWNLOADS
-----------------
2 variables x 10 years = 20 files, into data/raw/era5/:
  era5_cape_2015.nc ... era5_cape_2024.nc
  era5_cp_2015.nc   ... era5_cp_2024.nc
Files already downloaded are skipped, so you can re-run it safely.
CDS requests are queued server-side — a file can take minutes to appear.
This script waits for each one; expect the full run to take a while.

USAGE
-----
  python src/data/download_era5_storm.py            # real download
  python src/data/download_era5_storm.py --dry-run  # list what it would fetch
"""

import argparse
import sys
from pathlib import Path

DATASET = "reanalysis-era5-single-levels"
# BC box, in the order CDS expects: North, West, South, East.
AREA = [60, -139, 48, -114]
YEARS = list(range(2015, 2025))
MONTHS = [f"{m:02d}" for m in range(3, 11)]  # March-October
DAYS = [f"{d:02d}" for d in range(1, 32)]
HOURS = [f"{h:02d}:00" for h in range(24)]

VARIABLES = {
    # CDS variable name -> short name used in our file names
    "convective_available_potential_energy": "cape",
    "convective_precipitation": "cp",
}


def plan():
    """Return the list of (variable, year, target path) to fetch."""
    jobs = []
    for cds_var, short in VARIABLES.items():
        for year in YEARS:
            path = Path("data/raw/era5") / f"era5_{short}_{year}.nc"
            jobs.append((cds_var, short, year, path))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="List the files that would be downloaded, without calling CDS.")
    args = parser.parse_args()

    jobs = plan()
    if args.dry_run:
        print(f"Would download {len(jobs)} files into data/raw/era5/:")
        for cds_var, short, year, path in jobs:
            print(f"  {path}  ({cds_var}, {year}, Mar-Oct, BC box)")
        print("\nNo CDS request was made. Run without --dry-run to download.")
        return 0

    try:
        import cdsapi
    except ImportError:
        print("ERROR: the 'cdsapi' package is not installed.")
        print("  pip install cdsapi   (or add cdsapi to requirements.txt first)")
        print("You also need a free CDS account and ~/.cdsapirc — see the header of")
        print("this script for the setup steps.")
        return 1

    Path("data/raw/era5").mkdir(parents=True, exist_ok=True)

    try:
        client = cdsapi.Client()
    except Exception as e:
        print("ERROR: could not create the CDS client. This usually means")
        print("~/.cdsapirc is missing or wrong. See the header of this script.")
        print(f"Detail: {e}")
        return 1

    failed = []
    for cds_var, short, year, path in jobs:
        if path.exists() and path.stat().st_size > 1_000_000:
            print(f"SKIP {path} (already downloaded, "
                  f"{path.stat().st_size / 1e6:.1f} MB)")
            continue
        print(f"Fetching {cds_var} {year} -> {path} ...")
        request = {
            "product_type": "reanalysis",
            "variable": [cds_var],
            "year": [str(year)],
            "month": MONTHS,
            "day": DAYS,
            "time": HOURS,
            "area": AREA,
            "format": "netcdf",
        }
        try:
            client.retrieve(DATASET, request).download(str(path))
            print(f"  OK {path} ({path.stat().st_size / 1e6:.1f} MB)")
        except Exception as e:
            print(f"  FAILED: {e}")
            failed.append((cds_var, year))

    print()
    if failed:
        print(f"{len(failed)} file(s) failed — re-run this script to retry them:")
        for cds_var, year in failed:
            print(f"  {cds_var} {year}")
        return 1
    print(f"All {len(jobs)} files downloaded into data/raw/era5/.")
    print("Next step: python src/features/build_storm_features.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
