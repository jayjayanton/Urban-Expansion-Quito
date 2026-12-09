
"""Mosaic Sentinel-2 spatial tiles into a single GeoTIFF.

Annual workflow:
    python scripts/mosaicing/mosaic_tiles.py --frequency annual --year 2025

Legacy monthly workflow:
    python scripts/mosaicing/mosaic_tiles.py --frequency monthly --year 2016 --period 01

Legacy quarterly workflow:
    python scripts/mosaicing/mosaic_tiles.py --frequency quarterly --year 2016 --period Q1
"""

import argparse
import logging
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.merge import merge

ROOT = Path(__file__).resolve().parents[2]
LOG = logging.getLogger("sentinel_mosaic")
NODATA = -9999.0

EXPECTED_BANDS = (
    "B02", "B03", "B04", "B08",
    "B11", "B12", "valid_count"
)


def mosaic(frequency, year, period=None, expected_tiles=None):

    # --------------------------------------------------
    # 1. Determine source directory and filename pattern
    # --------------------------------------------------

    if frequency == "annual":
        source_dir = ROOT / "data" / str(year) / "tiles"
        pattern = f"sentinel2_{year}_r*_c*.tif"

        output_dir = ROOT / "data" / "mosaics" / "annual"
        output_name = f"sentinel2_{year}_annual.tif"

    else:
        if period is None:
            raise ValueError(
                "--period is required for monthly/quarterly mosaics"
            )

        source_dir = (
            ROOT / "data" / "benchmarks" /
            frequency / str(year)
        )

        pattern = f"sentinel2_{year}_{period}_tile*.tif"

        output_dir = (
            ROOT / "data" / "mosaics" /
            frequency / str(year)
        )

        output_name = f"sentinel2_{year}_{period}_mosaic.tif"

    paths = sorted(source_dir.glob(pattern))

    if len(paths) < 2:
        raise ValueError(
            f"Need at least two tiles; found {len(paths)} "
            f"in {source_dir}"
        )

    LOG.info("Found %d tiles in %s", len(paths), source_dir)

    # --------------------------------------------------
    # 2. Validate expected annual tile coverage
    # --------------------------------------------------

    if frequency == "annual":

        tile_pattern = re.compile(
            rf"sentinel2_{year}_r(\d+)_c(\d+)\.tif$"
        )

        coordinates = set()

        for path in paths:
            match = tile_pattern.fullmatch(path.name)

            if match is None:
                raise ValueError(f"Invalid tile name: {path.name}")

            coordinates.add(
                (int(match.group(1)), int(match.group(2)))
            )

        if len(coordinates) != len(paths):
            raise ValueError("Duplicate annual tile coordinates")
        if expected_tiles is not None and len(paths) != expected_tiles:
            raise ValueError(f"Expected {expected_tiles} tiles, found {len(paths)}")

        rows = max(row for row, _ in coordinates) + 1
        cols = max(col for _, col in coordinates) + 1
        if len(coordinates) != rows * cols:
            raise ValueError("Missing spatial tiles in the annual grid")

    # Validate inputs one at a time so a large grid does not exhaust file handles.
    with rasterio.open(paths[0]) as reference:
        crs, count, res = reference.crs, reference.count, reference.res
        descriptions, nodata = reference.descriptions, reference.nodata
    if frequency == "annual":
        if crs is None or crs.to_epsg() != 32717:
            raise ValueError("Expected EPSG:32717")
        if count != 7 or descriptions != EXPECTED_BANDS:
            raise ValueError(f"Unexpected annual bands: {descriptions}")

    for path in paths[1:]:
        with rasterio.open(path) as src:
            if src.crs != crs or src.res != res:
                raise ValueError(f"CRS or resolution mismatch: {path}")
            if (src.count, src.descriptions, src.nodata) != (count, descriptions, nodata):
                raise ValueError(f"Band count, descriptions or nodata mismatch: {path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / output_name
    with TemporaryDirectory(dir=output_dir) as staging:
        temporary = Path(staging) / output.name
        merge(
            paths, method="first", nodata=NODATA, dst_path=temporary, mem_limit=64,
            dst_kwds=dict(driver="GTiff", nodata=NODATA, compress="deflate",
                          predictor=3, tiled=True, blockxsize=256, blockysize=256),
        )
        with rasterio.open(temporary, "r+") as dst:
            for i, name in enumerate(descriptions, 1):
                dst.set_band_description(i, name)
            dst.update_tags(year=str(year), period=period or "annual",
                            frequency=frequency, source_tiles=len(paths))
            LOG.info("Mosaic dimensions: %d x %d", dst.width, dst.height)
            if frequency == "annual" and LOG.isEnabledFor(logging.INFO):
                log_coverage(dst)
        temporary.replace(output)
    LOG.info("Saved mosaic: %s", output)
    return output


def log_coverage(dataset):
    """Accumulate annual observation statistics one output block at a time."""
    count = zeros = three_or_more = 0
    total = 0.0
    maximum = -np.inf
    for _, window in dataset.block_windows(7):
        block = dataset.read(7, window=window)
        valid = block[block != NODATA]
        if not valid.size:
            continue
        count += valid.size
        zeros += np.count_nonzero(valid == 0)
        three_or_more += np.count_nonzero(valid >= 3)
        total += valid.sum(dtype="float64")
        maximum = np.maximum(maximum, valid.max())
    if count:
        LOG.info("Pixels with zero observations: %.2f%%", 100 * zeros / count)
        LOG.info("Pixels with >=3 observations: %.2f%%", 100 * three_or_more / count)
        LOG.info("Mean valid observations: %.2f", total / count)
        LOG.info("Maximum valid observations: %.0f", maximum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--frequency",
        required=True,
        choices=("annual", "quarterly", "monthly")
    )
    parser.add_argument(
        "--year",
        type=int,
        default=2025
    )
    parser.add_argument(
        "--period",
        default=None
    )
    parser.add_argument(
        "--expected-tiles",
        type=int,
        default=None
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s"
    )
    mosaic(
        frequency=args.frequency,
        year=args.year,
        period=args.period,
        expected_tiles=args.expected_tiles
    )
