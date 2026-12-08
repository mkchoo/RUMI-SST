"""Blend a complete rectangular set of overlapping patches for one day."""
import re
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from netCDF4 import Dataset


SIZE = 400
STRIDE = SIZE // 2
PATCH_NAME = re.compile(r"(?:(?P<region>.+)_)?(?P<date>\d{8})_r(?P<row>\d+)_c(?P<col>\d+)")


def patch_grid(directory, date=None):
    """Return ordered (row, column, path) records in the global 0.02° grid."""
    records = []
    domains = set()
    for path in Path(directory).glob("*.nc"):
        m = PATCH_NAME.fullmatch(path.stem)
        if m and (date is None or date == m["date"]):
            domains.add((m["region"], m["date"]))
            records.append((int(m["row"]), int(m["col"]), path))
    if len(domains) != 1:
        raise ValueError("Select one domain and one date of [region_]YYYYMMDD_rROW_cCOL.nc patches.")
    records.sort()
    rows = sorted({r for r, _, _ in records})
    cols = sorted({c for _, c, _ in records})
    if ([(r, c) for r, c, _ in records] != [(r, c) for r in rows for c in cols]
            or any(np.any(np.diff(axis) != STRIDE) for axis in (rows, cols))):
        raise ValueError(f"Expected one patch at every position on a {STRIDE}-pixel stride.")
    return records


def axis_weight(pos, first, last, size=SIZE):
    """Use Hann weights in overlaps, and a unit weight at the outside edges."""
    k = np.arange(size, dtype=np.float32)
    w = 0.5 - 0.5 * np.cos(2.0 * np.pi * k / (size - 1))
    if pos == first:
        w[:size // 2] = 1
    if pos == last:
        w[size // 2:] = 1
    return w


def patch_axes(path):
    with Dataset(path) as ds:
        axes = []
        for name in ("lat", "lon"):
            group = ds.groups.get("l3s", ds)
            var = group.variables.get(name)
            if var is None:
                var = ds.variables[name]
            axes.append(np.asarray(np.ma.filled(var[:], np.nan), dtype=np.float32))
    return axes


def place_axis(axis, offset, values, step):
    if values.shape != (SIZE,) or not np.allclose(np.diff(values), step, rtol=0, atol=3e-5):
        raise ValueError("Patch coordinates must be regular 0.02° latitude and longitude axes.")
    target = axis[offset:offset + SIZE]
    overlap = np.isfinite(target)
    if not np.allclose(target[overlap], values[overlap], rtol=0, atol=3e-5):
        raise ValueError("Patch coordinates disagree in the overlap. Check filename row and column.")
    target[:] = values


def write_mosaic(output, grid, predictions, steps, seed):
    """Consume (SST, sum of physical step variances, ocean mask) in grid order.

    Keep one 400-row strip in memory. The finished rows cannot receive further
    contributions once the northern half of the current patch row is complete.
    """
    first_row, last_row = grid[0][0], grid[-1][0]
    first_col, last_col = min(c for _, c, _ in grid), max(c for _, c, _ in grid)
    height, width = last_row - first_row + SIZE, last_col - first_col + SIZE
    lat, lon = np.full(height, np.nan, "f4"), np.full(width, np.nan, "f4")
    sums = np.zeros((3, SIZE, width), dtype=np.float32)  # SST, variance sum, weight
    excluded = np.zeros((SIZE, width), dtype=bool)
    denominator = np.sum((1 - np.arange(steps, dtype=np.float64) / steps) ** 2)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=output.parent) as tmp:
        pending = Path(tmp) / "mosaic.nc"
        with Dataset(pending, "w") as ds:
            ds.createDimension("lat", height)
            ds.createDimension("lon", width)
            for name, unit in (("lat", "degrees_north"), ("lon", "degrees_east")):
                ds.createVariable(name, "f4", (name,)).units = unit
            dims = ("lat", "lon")
            for name in ("sst", "sigma_model"):
                ds.createVariable(name, "f4", dims, zlib=True, complevel=2, fill_value=np.float32(np.nan)).units = "degree_C"
            ds.createVariable("land_mask", "u1", dims, zlib=True, complevel=2).long_name = "union of excluded patch pixels"
            ds.current_date = PATCH_NAME.fullmatch(grid[0][2].stem)["date"]
            ds.sampling_steps, ds.noise_seed = steps, seed
            ds["sigma_model"].long_name = "Model-predicted SST uncertainty along one rectified-flow trajectory"
            ds["sigma_model"].definition = ("For each patch, sum clean-SST variances over the steps. "
                                            "Take the Hann-weighted mean across overlapping patches, "
                                            "divide by sum((1-k/N)^2), then take the square root.")
            pairs = zip(grid, predictions, strict=True)
            for row, patches in groupby(pairs, key=lambda item: item[0][0]):
                y = row - first_row
                wy = axis_weight(row, first_row, last_row)
                for (_, col, path), (sst, variance, ocean) in patches:
                    x = col - first_col
                    yy, xx = patch_axes(path)
                    flip_y = slice(None, None, -1 if yy[0] < yy[-1] else 1)
                    flip_x = slice(None, None, -1 if xx[0] > xx[-1] else 1)
                    place_axis(lat, y, yy[flip_y], -.02)
                    place_axis(lon, x, xx[flip_x], .02)
                    valid = ocean[flip_y, flip_x]
                    weight = wy[:, None] * axis_weight(col, first_col, last_col) * valid
                    columns = slice(x, x + SIZE)
                    for acc, field in zip(sums[:2], (sst, variance)):
                        tile = field[flip_y, flip_x]
                        if not np.isfinite(tile[valid]).all():
                            raise ValueError(f"Nonfinite ocean prediction in {path}")
                        acc[:, columns] += weight * np.where(valid, tile, 0)
                    sums[2, :, columns] += weight
                    excluded[:, columns] |= ~valid
                n = SIZE if row == last_row else STRIDE
                good = ~excluded[:n]
                w = sums[2, :n]
                if not np.all(w[good] > 0):
                    raise ValueError("Valid ocean cells with no blending weight.")
                weight = np.where(good, w, np.nan)
                out_rows = slice(y, y + n)
                ds["sst"][out_rows, :] = sums[0, :n] / weight
                ds["sigma_model"][out_rows, :] = np.sqrt((sums[1, :n] / weight) / denominator)
                ds["land_mask"][out_rows, :] = ~good
                if row != last_row:
                    sums[:, :STRIDE] = sums[:, STRIDE:]
                    sums[:, STRIDE:] = 0
                    excluded[:STRIDE] = excluded[STRIDE:]
                    excluded[STRIDE:] = False
            ds["lat"][:] = lat
            ds["lon"][:] = lon
        pending.replace(output)
