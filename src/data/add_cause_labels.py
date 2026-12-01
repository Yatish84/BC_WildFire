"""
Step 3b — Add cause-split labels to the square-day panel.
Big Data wildfire project (CSCI 6686).

In plain words, what this does and why:
  Right now the panel has ONE label: "a fire started in this square
  tomorrow" (fire_next_day = 1 or 0). But the fires behind that label
  are two different kinds of fire, mixed together:
    - lightning fires (cause "N" for Natural), and
    - human-caused fires (cause "H").
  A lightning fire and a human-caused fire do not start for the same
  reason. Lightning fires happen where storms hit dry forest; human
  fires happen near roads, towns and campsites. One model trying to
  learn both at once has to learn two different patterns — and that
  is very likely part of why the first models are weak, and why
  latitude/longitude helped the south (where most human fires are)
  while hurting the north (where most fires are lightning).

  This script does NOT change any weather feature and does NOT train
  a model. It only splits the label you already have into three new
  labels, using the CAUSE column that is already in the NFDB file
  you downloaded:
    fire_next_day_lightning — a lightning fire started in this
        square tomorrow (cause N)
    fire_next_day_human     — a human-caused fire started in this
        square tomorrow (cause H)
    fire_next_day_unknown   — a fire with unknown cause started
        in this square tomorrow (cause U)
  Same-day versions of the three are added as diagnostics only,
  like fire_same_day in build_panel.py.

  After this runs, the next step is to train the same models once
  per label — lightning-only, then human-only — and compare. If the
  human-only model is much better than the lightning-only one, that
  IS a finding: it says the predictable part of the problem is the
  human part, and the lightning part needs lightning data (see
  eccc-lightning-data-enquiry-draft.md in this folder).

What this needs (already on your Mac — no new download):
  - data/processed/panel_2015-2024.parquet (the built panel; or
    panel_lags_2015-2024.parquet — use --panel to point at it)
  - data/raw/NFDB_point_20260811.txt (already downloaded)

How to run (from the project folder, virtual environment activated):
    python src/data/add_cause_labels.py
    python src/data/add_cause_labels.py --panel data/processed/panel_lags_2015-2024.parquet

Output: data/processed/panel_causes_2015-2024.parquet
  (or panel_causes_... matching the input name). The original panel
  file is NOT changed.

Numbers to expect (checked from the real NFDB file, 13 Nov 2026):
  BC-agency fires, 2015-2024, Apr-Oct, counted by report date:
  lightning (N) 9,692; human (H) 5,027; unknown (U) 261;
  total 14,980. The panel positives will be fewer than that, for
  two honest reasons the script prints: (1) about 12.9% of fires
  have no panel row the day before the fire, so they cannot be a
  label at all; (2) several fires can start in the same square on
  the same day, and the label is ">=1 fire", so they collapse into
  one row. A square-day can also hold BOTH a lightning and a human
  fire — the script counts those overlaps instead of hiding them.

Two things this script is careful about (same traps as build_panel.py):
  1. Filter NFDB by SRC_AGENCY == 'BC' FIRST. The BC lat/lon box
     also contains Alberta fires; labelling by box alone would mark
     BC squares as "fire" for Alberta fires.
  2. A fire is assigned to a square by rounding its lat/lon to the
     NEAREST 0.25-degree grid point — the same rule Yatish approved
     on 2026-11-10, so the cause labels line up with the existing
     fire_next_day label exactly.
"""

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW = PROJECT_ROOT / "data" / "raw"
PROCESSED = PROJECT_ROOT / "data" / "processed"

CAUSE_NAMES = {"N": "lightning", "H": "human", "U": "unknown"}


def load_fire_square_days_by_cause() -> dict[str, set]:
    """BC fires as (date, lat_grid, lon_grid), split by cause.

    Returns one set per cause code: {"N": {...}, "H": {...}, "U": {...}}.
    CAUSE in NFDB: N = Natural (lightning), H = Human, U = Unknown.
    """
    nfdb = RAW / "NFDB_point_20260811.txt"
    if not nfdb.exists():
        raise SystemExit(f"Missing NFDB file: {nfdb}")
    fires = pd.read_csv(
        nfdb,
        usecols=["SRC_AGENCY", "LATITUDE", "LONGITUDE", "REP_DATE", "CAUSE"],
        low_memory=False,
    )
    n_total = len(fires)
    fires = fires[fires["SRC_AGENCY"] == "BC"]
    fires = fires.dropna(subset=["REP_DATE"])
    fires["date"] = pd.to_datetime(fires["REP_DATE"]).dt.strftime("%Y-%m-%d")
    in_box = (
        fires["LATITUDE"].between(48, 60) & fires["LONGITUDE"].between(-139, -114)
    )
    print(f"  NFDB: {n_total:,} fires in file; {len(fires):,} BC-agency fires "
          f"with a report date ({(~in_box).sum()} outside the BC box)")
    fires = fires[in_box]
    # Round each fire to the nearest 0.25-degree grid point (approved rule).
    fires["latitude"] = (fires["LATITUDE"] * 4).round() / 4
    fires["longitude"] = (fires["LONGITUDE"] * 4).round() / 4
    fires["cause"] = fires["CAUSE"].astype(str).str.strip()
    other = fires[~fires["cause"].isin(CAUSE_NAMES)]
    if len(other):
        print(f"  WARNING: {len(other)} BC fires have a cause code outside "
              f"N/H/U {sorted(other['cause'].unique())} — they are left out "
              f"of all three labels, so the three labels will sum to less "
              f"than fire_next_day. Check them before trusting the split.")
    by_cause = {}
    for code, name in CAUSE_NAMES.items():
        subset = fires[fires["cause"] == code]
        by_cause[code] = set(
            zip(subset["date"], subset["latitude"], subset["longitude"])
        )
        print(f"  cause {code} ({name}): {len(subset):,} fires -> "
              f"{len(by_cause[code]):,} distinct fire square-days "
              f"(all dates in the file)")
    return by_cause


def add_cause_labels(panel_path: Path) -> Path:
    """Add the three cause labels to a copy of the panel. Returns its path."""
    if not panel_path.exists():
        raise SystemExit(f"Panel file not found: {panel_path}\n"
                         f"Build it first with src/data/build_panel.py")
    panel = pd.read_parquet(panel_path)
    print(f"Loaded panel: {len(panel):,} rows, columns: "
          f"{', '.join(panel.columns)}")
    if "fire_next_day" not in panel.columns:
        raise SystemExit("Panel has no fire_next_day column — is this the "
                         "built panel (data/processed/panel_2015-2024.parquet)?")

    by_cause = load_fire_square_days_by_cause()

    panel["date_dt"] = pd.to_datetime(panel["date"])
    panel["next_date"] = (
        panel["date_dt"] + pd.Timedelta(days=1)
    ).dt.strftime("%Y-%m-%d")

    for code, name in CAUSE_NAMES.items():
        days = by_cause[code]
        panel[f"fire_next_day_{name}"] = [
            1 if (d, lat, lon) in days else 0
            for d, lat, lon in zip(
                panel["next_date"], panel["latitude"], panel["longitude"]
            )
        ]
        panel[f"fire_same_day_{name}"] = [
            1 if (d, lat, lon) in days else 0
            for d, lat, lon in zip(
                panel["date"], panel["latitude"], panel["longitude"]
            )
        ]
    panel = panel.drop(columns=["date_dt", "next_date"])

    print("\nCause-split labels (1-day-ahead, next-day):")
    total_next = int(panel["fire_next_day"].sum())
    summed = 0
    for code, name in CAUSE_NAMES.items():
        n = int(panel[f"fire_next_day_{name}"].sum())
        summed += n
        print(f"  fire_next_day_{name}: {n:,} rows "
              f"({100 * n / max(total_next, 1):.1f}% of the "
              f"{total_next:,} fire_next_day=1 rows)")
    print(f"  sum of the three: {summed:,} vs fire_next_day total "
          f"{total_next:,}")
    if summed > total_next:
        overlap = summed - total_next
        print(f"  -> {overlap:,} square-days hold MORE THAN ONE kind of "
              f"fire tomorrow (e.g. a lightning and a human fire in the "
              f"same square on the same day). That is real, not a bug: "
              f"the three labels are each '>=1 fire of this cause'.")
    elif summed < total_next:
        print(f"  -> {total_next - summed:,} fire rows are in NONE of the "
              f"three labels (unexpected cause code — see the warning "
              f"above). Do not train on the split until that is explained.")

    # Coverage check per cause: fires with no panel row the day before.
    panel_keys = set(zip(panel["date"], panel["latitude"], panel["longitude"]))
    print("\nCoverage (fires that cannot be predicted from this panel):")
    for code, name in CAUSE_NAMES.items():
        in_range = [
            d for d in by_cause[code]
            if "2015-04-01" <= d[0] <= "2024-11-01"
        ]
        missing_prev = [
            d for d in in_range
            if ((pd.to_datetime(d[0]) - pd.Timedelta(days=1))
                .strftime("%Y-%m-%d"), d[1], d[2]) not in panel_keys
        ]
        print(f"  {name}: {len(missing_prev):,} of {len(in_range):,} fire "
              f"square-days ({100 * len(missing_prev) / max(len(in_range), 1):.1f}%) "
              f"have no panel row the day before the fire")

    out_name = panel_path.name.replace("panel_", "panel_causes_", 1)
    if out_name == panel_path.name:
        out_name = "panel_causes_" + panel_path.name
    out = PROCESSED / out_name
    panel.to_parquet(out, index=False)
    print(f"\nSaved: {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print("  Columns:", ", ".join(panel.columns))
    print("\nNext step: train the same models once per cause label — copy "
          "src/models/train_models_latlon.py, change LABEL to "
          "fire_next_day_lightning, then to fire_next_day_human, and "
          "compare PR-AUC, ROC-AUC and recall per cause on 2022-2023.")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel",
        default=str(PROCESSED / "panel_2015-2024.parquet"),
        help="built panel to label, e.g. data/processed/"
             "panel_lags_2015-2024.parquet",
    )
    args = parser.parse_args()
    add_cause_labels(Path(args.panel))
    print("Done.")
