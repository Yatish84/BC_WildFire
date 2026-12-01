"""
Download the two raw datasets behind the human-ignition features.
Big Data wildfire project (CSCI 6686).

In plain words: this script fetches the maps we need — every road in BC,
and how many people live in each 100-metre patch of Canada — and saves
them under data/external/. Nothing is processed here; the feature
building happens in src/features/build_human_features.py.

Sources (both checked live on 2026-11-13, free, no account needed):
  1. BC Digital Road Atlas — full-province File Geodatabase, ~297 MB.
     https://nrs.objectstore.gov.bc.ca/itqlyp/DRA_Public/dgtl_road_atlas.gdb.zip
     Verified by HEAD: 200 OK, 310,753,311 bytes.
  2. WorldPop Canada 2020 — population counts, 100 m GeoTIFF, 3.55 GB.
     https://data.worldpop.org/GIS/Population/Global_2000_2020/2020/CAN/can_ppp_2020.tif
     Verified by HEAD: 200 OK, image/tiff, 3,817,045,851 bytes.
     Licence: CC BY 4.0. Note the path pattern — year folder + CAN folder —
     earlier guesses without those folders returned 404.

Two things to know before you run it:
  - The WorldPop file is 3.55 GB because it covers all of Canada at 100 m.
    The build script only reads the BC window out of it, so the download
    is one big file but the work after it is small. Make sure you have
    ~4 GB free in data/external/ (plus ~300 MB for the roads).
  - Downloads are resumable: if a download is interrupted, re-running
    this script picks up where it stopped instead of starting over.
    A file already on disk with exactly the expected size is skipped.

Run from the project folder on your Mac:
    python src/data/download_human_features.py
    python src/data/download_human_features.py --dry-run   # check links only
    python src/data/download_human_features.py --skip-worldpop
"""

import argparse
import sys
import urllib.request
from pathlib import Path

# --- Files to download: (key, url, expected bytes, relative path) --------
FILES = [
    (
        "roads",
        "https://nrs.objectstore.gov.bc.ca/itqlyp/DRA_Public/dgtl_road_atlas.gdb.zip",
        310_753_311,
        Path("data/external/roads/dgtl_road_atlas.gdb.zip"),
    ),
    (
        "population",
        "https://data.worldpop.org/GIS/Population/Global_2000_2020/2020/CAN/can_ppp_2020.tif",
        3_817_045_851,
        Path("data/external/population/can_ppp_2020.tif"),
    ),
]

CHUNK = 1024 * 1024  # 1 MB at a time


def head_size(url):
    """Return the Content-Length the server reports, or None if unknown."""
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as resp:
        size = resp.headers.get("Content-Length")
        return int(size) if size else None


def download(url, dest, expected_size):
    """Download url to dest, resuming a partial file if the server allows it."""
    dest.parent.mkdir(parents=True, exist_ok=True)

    already = dest.stat().st_size if dest.exists() else 0
    if expected_size and already == expected_size:
        print(f"  already complete ({already / 1e6:.1f} MB) — skipping")
        return True
    if already > 0:
        print(f"  resuming from {already / 1e6:.1f} MB already on disk")

    req = urllib.request.Request(url)
    if already > 0:
        req.add_header("Range", f"bytes={already}-")

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            # If the server ignored our Range request it answers 200 and
            # starts from the beginning — then the partial file is useless.
            if resp.status == 200 and already > 0:
                print("  server does not support resume — restarting from 0")
                already = 0
                mode = "wb"
            else:
                mode = "ab" if already > 0 else "wb"
            total = expected_size or already + int(
                resp.headers.get("Content-Length", 0)
            )
            done = already
            last_pct = -1
            with open(dest, mode) as f:
                while True:
                    chunk = resp.read(CHUNK)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        pct = int(100 * done / total)
                        if pct != last_pct and pct % 5 == 0:
                            print(f"  ... {pct}% ({done / 1e6:.0f} / {total / 1e6:.0f} MB)")
                            last_pct = pct
    except Exception as exc:  # noqa: BLE001 — report and let the user re-run
        print(f"  FAILED: {exc}")
        print("  Re-run this script to resume from where it stopped.")
        return False

    final = dest.stat().st_size
    if expected_size and final != expected_size:
        print(f"  WARNING: size mismatch — got {final}, expected {expected_size}")
        print("  Re-run this script to try to complete the download.")
        return False
    print(f"  done: {final / 1e6:.1f} MB, size matches")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Download into this folder instead of data/external/ (default: data/external/)",
    )
    parser.add_argument("--skip-roads", action="store_true", help="Skip the road atlas")
    parser.add_argument("--skip-worldpop", action="store_true", help="Skip WorldPop")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only check that the links answer, download nothing",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    base = Path(args.out_dir) if args.out_dir else repo_root / "data" / "external"

    ok = True
    for key, url, expected, rel in FILES:
        if key == "roads" and args.skip_roads:
            continue
        if key == "population" and args.skip_worldpop:
            continue
        dest = base / rel.relative_to(Path("data/external"))
        print(f"{key}: {url}")
        print(f"  -> {dest}  (expected {expected / 1e9:.2f} GB)")
        if args.dry_run:
            try:
                reported = head_size(url)
                print(f"  server reports {reported} bytes "
                      f"({'matches' if reported == expected else 'MISMATCH — check the link'})")
            except Exception as exc:  # noqa: BLE001
                print(f"  could not reach the link: {exc}")
                ok = False
            continue
        if not download(url, dest, expected):
            ok = False

    if args.dry_run:
        print("\nDry run finished — nothing was downloaded.")
    elif ok:
        print("\nAll downloads complete. Next step:")
        print("  python src/features/build_human_features.py")
    else:
        print("\nSomething did not finish. Re-run this script to resume.")
        sys.exit(1)


if __name__ == "__main__":
    main()
