"""
Build the human-ignition features, one row per 0.25-degree grid square.
Big Data wildfire project (CSCI 6686).

In plain words: for every square on our BC grid, measure how close people
are — because a human-caused fire needs a person nearby, and latitude/
longitude was only ever a rough stand-in for that. Four numbers per square:

  dist_road_km      distance from the square's centre to the nearest road
  road_km_in_square total length of road inside the square (km)
  population        people living inside the square (WorldPop 2020, summed)
  pop_3x3           people in the square plus its 8 neighbouring squares
                    (a rough "how built-up is the area around here" — this
                    stands in for distance-to-town, so no third dataset
                    is needed for the first version)

Why these four: a square beside a highway with people in it has a real
human-ignition mechanism; a roadless square 20 km into the bush does not.
Today the model cannot tell those two squares apart. After this, it can.

Inputs (see src/data/download_human_features.py):
  - data/external/roads/dgtl_road_atlas.gdb.zip (BC Digital Road Atlas)
  - data/external/population/can_ppp_2020.tif (WorldPop Canada 2020)
  - the panel, only to learn which squares exist (its lat/lon values):
    data/processed/panel_2015-2024.parquet by default

How it works, step by step:
  1. Read the distinct squares from the panel (~2,200 of them).
  2. Roads: unzip the geodatabase, read the road lines, reproject them
     to BC Albers (EPSG:3005, units are metres). Distances and lengths
     are measured in metres, then reported in km.
  3. Population: read the WorldPop raster in horizontal strips (never
     the whole 3.55 GB file at once), drop each 100 m pixel into the
     0.25-degree square its centre falls in, and add up the people.
  4. Write one row per square to data/processed/human_features.parquet.

Two things to know:
  - Roads and population are STATIC features: they describe a square,
    not a day. They are the same for every day of a square, so they are
    computed once here and joined onto the panel later by (latitude,
    longitude). Nothing here uses the fire label, so there is no leakage.
  - The WorldPop raster is a modelled estimate (census counts spread by
    a model), not a headcount. Fine as a model feature; do not quote
    its per-square numbers as exact population.

Run from the project folder on your Mac:
    pip install geopandas rasterio pyogrio   # once, in .bcwild_venv
    python src/features/build_human_features.py

Takes a few minutes: the road file is large, and the population raster
is read strip by strip. Progress is printed as it goes.
"""

import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import geopandas as gpd
    import rasterio
    from rasterio.windows import Window, from_bounds
    from shapely.geometry import box
    from shapely.strtree import STRtree
except ImportError as exc:  # noqa: BLE001
    print("Missing package:", exc)
    print("Run this once in your virtual environment, then re-run this script:")
    print("    pip install geopandas rasterio pyogrio")
    sys.exit(1)

# BC box, in degrees. Same box the panel uses.
LAT_MIN, LAT_MAX = 48.0, 60.0
LON_MIN, LON_MAX = -139.0, -114.0
GRID = 0.25  # degrees; the panel's grid spacing


def nearest_grid(value):
    """Round a coordinate to the nearest 0.25-degree grid point."""
    return round(value / GRID) * GRID


def load_squares(panel_path):
    """Distinct (latitude, longitude) pairs from the panel."""
    panel = pd.read_parquet(panel_path, columns=["latitude", "longitude"])
    squares = panel.drop_duplicates().reset_index(drop=True)
    print(f"squares from panel: {len(squares)}")
    return squares


def load_roads(roads_zip, work_dir):
    """Unzip the DRA geodatabase (if needed) and read the road lines.

    The folder inside the zip is not guaranteed to be called
    dgtl_road_atlas.gdb, so after unzipping we look for whatever
    *.gdb folder is actually there instead of assuming the name.
    """
    gdb_dirs = sorted(work_dir.glob("*.gdb"))
    if not gdb_dirs:
        print("unzipping the road atlas (one-time, ~1 GB unpacked)...")
        with zipfile.ZipFile(roads_zip) as zf:
            zf.extractall(work_dir)
        gdb_dirs = sorted(work_dir.glob("*.gdb"))
    if not gdb_dirs:
        # The .gdb folder may be nested one level deeper in the zip.
        gdb_dirs = sorted(work_dir.rglob("*.gdb"))
    if not gdb_dirs and list(work_dir.glob("*.gdbtable")):
        # The zip stored the geodatabase's CONTENTS flat in the folder
        # (a00000001.gdbtable, .gdbtablx, .atx, .spx, ...) with no .gdb
        # folder around them. GDAL only opens a file geodatabase as a
        # .gdb folder, so gather the loose files into one. The zip file
        # itself is left where it is.
        gdb_dir = work_dir / "dgtl_road_atlas.gdb"
        gdb_dir.mkdir(exist_ok=True)
        print("  the zip stored the geodatabase files flat — gathering "
              f"them into {gdb_dir.name} ...")
        moved = 0
        for p in sorted(work_dir.iterdir()):
            if p.is_file() and p.suffix.lower() != ".zip":
                p.rename(gdb_dir / p.name)
                moved += 1
        print(f"  moved {moved} files")
        gdb_dirs = [gdb_dir]
    if not gdb_dirs:
        print("ERROR: no .gdb folder found after unzipping the road atlas.")
        print(f"Contents of {work_dir}:")
        for p in sorted(work_dir.iterdir()):
            print("   ", p.name)
        print("Please run this and send me the output:")
        print(f"   unzip -l {roads_zip} | head -30")
        sys.exit(1)
    gdb_dir = gdb_dirs[0]
    if len(gdb_dirs) > 1:
        print(f"  note: found {len(gdb_dirs)} .gdb folders, using {gdb_dir.name}")
    print(f"reading roads from {gdb_dir} ...")

    # The geodatabase holds more than one layer: a 1-row VERSION table
    # (the default pyogrio picks when no layer is given), plus the road
    # layers. The one we want is the Master Partially-Attributed Roads
    # layer (MPAR) — the dataset the BC Data Catalogue lists. Use
    # pyogrio to list the layers, not fiona, which may not be installed.
    try:
        import pyogrio

        layers = [name for name, _geom in pyogrio.list_layers(str(gdb_dir))]
    except Exception:  # noqa: BLE001
        layers = []
    layer = next((l for l in layers if "MPAR" in l.upper()),
                 next((l for l in layers if "ROAD" in l.upper()), None))
    print(f"  layers: {layers}" if layers else "  could not list layers — reading default")
    print(f"  layer: {layer}" if layer else "  layer: (default)")
    roads = gpd.read_file(gdb_dir, layer=layer) if layer else gpd.read_file(gdb_dir)
    if not isinstance(roads, gpd.GeoDataFrame) or roads.crs is None:
        print("ERROR: the layer that was read has no map geometry "
              f"(it returned {type(roads).__name__} with {len(roads)} rows).")
        print("The road layer should be DGTL_ROAD_ATLAS_MPAR_SP.")
        sys.exit(1)
    print(f"  road segments: {len(roads):,}")
    print(f"  CRS in file: {roads.crs}")
    return roads.to_crs("EPSG:3005")  # BC Albers, metres


def road_features(squares, roads_3005):
    """Distance to nearest road + road length inside each square (km)."""
    print("measuring road distances (BC Albers, metres)...")
    centres = gpd.GeoDataFrame(
        squares, geometry=gpd.points_from_xy(squares["longitude"], squares["latitude"]),
        crs="EPSG:4326",
    ).to_crs("EPSG:3005")

    tree = STRtree(roads_3005.geometry.values)
    dist_m = []
    for i, pt in enumerate(centres.geometry):
        nearest_idx = tree.nearest(pt)
        dist_m.append(pt.distance(roads_3005.geometry.values[nearest_idx]))
        if (i + 1) % 500 == 0:
            print(f"  ... {i + 1}/{len(centres)} centres")
    dist_km = np.array(dist_m) / 1000.0

    print("measuring road length inside each square...")
    sindex = roads_3005.sindex
    half = GRID / 2
    road_km = []
    for i, (lat, lon) in enumerate(zip(squares["latitude"], squares["longitude"])):
        square = box(lon - half, lat - half, lon + half, lat + half)
        square_3005 = gpd.GeoSeries([square], crs="EPSG:4326").to_crs("EPSG:3005").iloc[0]
        cand = sindex.query(square_3005, predicate="intersects")
        if len(cand) == 0:
            road_km.append(0.0)
        else:
            clipped = roads_3005.geometry.values[cand].intersection(square_3005)
            road_km.append(float(np.sum([g.length for g in clipped])) / 1000.0)
        if (i + 1) % 500 == 0:
            print(f"  ... {i + 1}/{len(squares)} squares")
    return dist_km, np.array(road_km)


def _population_features(squares, pop_tif):
    """Sum WorldPop people per square, reading the raster strip by strip.

    The raster is ~3.55 GB for all of Canada; only the BC window is read,
    in 512-row strips, so memory stays small. Each pixel is dropped into
    the 0.25-degree square its centre falls in.
    """
    pop = {}  # (ilat, ilon) in quarter-degree units -> people
    with rasterio.open(pop_tif) as src:
        print(f"population raster: {src.width} x {src.height} pixels, "
              f"CRS {src.crs}, nodata {src.nodata}")
        window = from_bounds(LON_MIN, LAT_MIN, LON_MAX, LAT_MAX, src.transform)
        window = window.round_lengths().round_offsets()
        print(f"BC window: {int(window.width)} x {int(window.height)} pixels")
        transform = src.window_transform(window)
        nodata = src.nodata
        rows_total = int(window.height)
        for row_off in range(0, rows_total, 512):
            height = min(512, rows_total - row_off)
            block = src.read(
                1, window=Window(window.col_off, window.row_off + row_off,
                                 window.width, height)
            )
            # Pixel-centre coordinates for this block.
            cols, rows = np.meshgrid(
                np.arange(window.width), np.arange(row_off, row_off + height)
            )
            xs, ys = rasterio.transform.xy(transform, rows, cols)
            lons = np.array(xs).ravel()
            lats = np.array(ys).ravel()
            vals = block.ravel().astype(np.float64)
            keep = (lats >= LAT_MIN) & (lats <= LAT_MAX) & \
                   (lons >= LON_MIN) & (lons <= LON_MAX)
            if nodata is not None:
                keep &= vals != nodata
            keep &= vals > 0
            if not keep.any():
                continue
            ilat = np.round(lats[keep] / GRID).astype(int)
            ilon = np.round(lons[keep] / GRID).astype(int)
            key = ilat * 10000 + ilon  # single integer key per square
            uniq, inv = np.unique(key, return_inverse=True)
            sums = np.bincount(inv, weights=vals[keep])
            for k, s in zip(uniq, sums):
                pop[int(k)] = pop.get(int(k), 0.0) + float(s)
            if (row_off // 512) % 10 == 0:
                print(f"  ... raster rows {row_off + height}/{rows_total}")
    # Map the accumulated sums back onto our squares.
    population = []
    for lat, lon in zip(squares["latitude"], squares["longitude"]):
        key = int(round(lat / GRID)) * 10000 + int(round(lon / GRID))
        population.append(pop.get(key, 0.0))
    return np.array(population)


def add_neighbours(squares, population):
    """People in the square plus its 8 neighbouring squares."""
    lookup = {
        (round(lat / GRID), round(lon / GRID)): p
        for lat, lon, p in zip(squares["latitude"], squares["longitude"], population)
    }
    pop_3x3 = []
    for lat, lon in zip(squares["latitude"], squares["longitude"]):
        ilat, ilon = round(lat / GRID), round(lon / GRID)
        total = 0.0
        for dlat in (-1, 0, 1):
            for dlon in (-1, 0, 1):
                total += lookup.get((ilat + dlat, ilon + dlon), 0.0)
        pop_3x3.append(total)
    return np.array(pop_3x3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", default="data/processed/panel_2015-2024.parquet",
                        help="Panel parquet (only its lat/lon values are used)")
    parser.add_argument("--roads", default="data/external/roads/dgtl_road_atlas.gdb.zip",
                        help="BC Digital Road Atlas zip")
    parser.add_argument("--population", default="data/external/population/can_ppp_2020.tif",
                        help="WorldPop Canada 2020 GeoTIFF")
    parser.add_argument("--out", default="data/processed/human_features.parquet",
                        help="Output parquet, one row per square")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    panel_path = repo_root / args.panel
    roads_zip = repo_root / args.roads
    pop_tif = repo_root / args.population
    out_path = repo_root / args.out

    for path, what in [(panel_path, "panel"), (roads_zip, "road atlas zip"),
                       (pop_tif, "WorldPop GeoTIFF")]:
        if not path.exists():
            print(f"MISSING {what}: {path}")
            print("Run src/data/download_human_features.py first.")
            sys.exit(1)

    squares = load_squares(panel_path)

    roads_3005 = load_roads(roads_zip, roads_zip.parent)
    dist_road_km, road_km_in_square = road_features(squares, roads_3005)
    del roads_3005

    population = _population_features(squares, pop_tif)
    pop_3x3 = add_neighbours(squares, population)

    out = squares.copy()
    out["dist_road_km"] = dist_road_km
    out["road_km_in_square"] = road_km_in_square
    out["population"] = population
    out["pop_3x3"] = pop_3x3
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)

    print(f"\nwrote {out_path} — {len(out)} squares")
    print(f"  dist_road_km: median {np.median(dist_road_km):.2f} km, "
          f"squares within 1 km of a road: {(dist_road_km <= 1).mean() * 100:.1f}%")
    print(f"  road_km_in_square: median {np.median(road_km_in_square):.2f} km, "
          f"max {road_km_in_square.max():.1f} km")
    print(f"  population: median {np.median(population):.0f} people, "
          f"max {population.max():,.0f}")
    print(f"  total people summed over BC squares: {population.sum():,.0f}")
    print("\nNext step: python src/features/check_human_features.py")


if __name__ == "__main__":
    main()
