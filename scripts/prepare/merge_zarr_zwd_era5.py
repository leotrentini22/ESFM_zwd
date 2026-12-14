"""Merge the per-year zwd_era5_<year>.zarr stores (see create_zarr_zwd_era5.py) into
one zwd_era5.zarr spanning 2010-2020.

The per-year split exists only to let SLURM array tasks build years without racing
on shared zarr metadata (see create_zarr_zwd_era5.py's docstring); once all years
are on disk there's no reason to keep them separate. A single store also matches
how the ZWDX label is laid out (create_zarr_zwdx.py) and how the aurora training
loader reads it: zwd-into-aurora/inference_direct.py opens `extended_path` entries
with a plain xr.open_zarr(<single path>), not a glob or open_mfdataset.

Appends one year at a time rather than an xr.open_mfdataset(...).to_zarr(...) in a
single call, mirroring create_zarr_zwdx.py. Both source and destination stay
dask-backed throughout -- to_zarr streams per output chunk (TIME_CHUNK), so memory
stays bounded regardless of how many years are merged; no .compute() needed.

Run with: sbatch scripts/prepare/merge_zarr_zwd_era5.sh
Or directly: conda activate zarr_env && python scripts/prepare/merge_zarr_zwd_era5.py
"""

import time

import xarray as xr
import zarr

from create_zarr_zwd_era5 import OUTPUT_DIR, TIME_CHUNK

YEARS = range(2010, 2021)
MERGED_ZARR = f"{OUTPUT_DIR}/zwd_era5.zarr"


def main():
    t0 = time.time()
    for i, year in enumerate(YEARS):
        src = f"{OUTPUT_DIR}/zwd_era5_{year}.zarr"
        ds = xr.open_zarr(src)
        print(f"[{i + 1}/{len(YEARS)}] {src} ({ds.sizes['time']} steps) "
              f"-- {time.time() - t0:.0f}s elapsed", flush=True)

        if i == 0:
            encoding = {"zwd_era5": {
                "chunks": (TIME_CHUNK, ds.sizes["latitude"], ds.sizes["longitude"]),
                "dtype": "float32",
            }}
            ds.to_zarr(MERGED_ZARR, mode="w", encoding=encoding,
                       consolidated=False, zarr_version=2)
        else:
            ds.to_zarr(MERGED_ZARR, mode="a", append_dim="time",
                       consolidated=False, zarr_version=2)

    zarr.consolidate_metadata(MERGED_ZARR)
    print(f"Done in {time.time() - t0:.0f}s: {MERGED_ZARR}")


if __name__ == "__main__":
    main()
