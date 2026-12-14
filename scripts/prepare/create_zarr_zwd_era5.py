"""Build one year of the zwd_era5 zarr: 13-level wet-refractivity ZWD from ERA5.

This is the ERA5-only counterpart to the ZWDX (GNSS) label -- same integrator
(zwdlib.physics.integrate_zwd) as the rest of this repo, so the two are directly
comparable downstream (e.g. training a model on zwd_era5 vs. zwdx as separate
targets in another repo).

Sampled every STEP_HOURS hours (00, 03, ..., 21 UTC), matching the temporal
resolution of MSWEP precipitation, the field this is meant to be trained
alongside -- ERA5 is natively hourly, so this is a plain subsample, no
interpolation. 3x fewer timesteps than hourly means 3x less storage and 3x less
build time for the same calendar range.

Processes CHUNK_STEPS sampled timestamps at a time, entirely in memory, and
appends each chunk to the output zarr. CHUNK_STEPS bounds peak memory, not just
convenience: zwdlib's numpy integrator upcasts to float64 and builds several
full-size temporaries, so peak RSS scales at ~0.85 GB per timestep in a chunk
(measured on a dedicated debug-partition node) -- CHUNK_STEPS=48 stays at ~41 GB,
comfortably under the 64G job memory request.

Measured per-timestep read cost is ~0.10s IF selected via a contiguous
``sel(time=slice(...))`` -- but WB2 stores one zarr chunk per single hour, and
selecting 3-hourly steps via a label list (``sel(time=<list>)``) makes xarray fall
back to a scattered/fancy-indexing path that measured 5x slower (0.10s -> 0.51s/
timestep) for identical bytes read. Slicing the full contiguous span first and
then striding positionally (``isel(time=slice(0, None, STEP_HOURS))``) recovers
the fast path while still landing on the right timestamps -- that's what this does.
Combined with ~0.33s/timestep integration, a full year at 3-hourly (~2920 steps)
is ~21 min. Still one year per invocation, run as a SLURM array job, one task per
year (see create_zarr_zwd_era5.sh), since a single job covering all of 2010-2020
would still run far longer than any partition's queue likes to see from one task.

One output store per year (zwd_era5_<year>.zarr) rather than one shared store,
since concurrent array tasks appending to the same zarr store would race on its
metadata. Open them together downstream with xr.open_mfdataset("zwd_era5_*.zarr").

Run with: sbatch scripts/prepare/create_zarr_zwd_era5.sh
Or for a single year directly: conda activate zarr_env && \\
    python scripts/prepare/create_zarr_zwd_era5.py 2015
"""

import os
import sys
import time
from pathlib import Path

import pandas as pd
import xarray as xr
import zarr

# zwdlib lives under scripts/postprocess/, not scripts/prepare/; add it to sys.path
# so this script reuses the same integrator as the rest of the repo instead of
# forking the physics (zwdlib/__init__ then puts the repo root on sys.path too).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "postprocess"))
from zwdlib import io as zio
from zwdlib.physics import ascending_levels, integrate_zwd

STEP_HOURS = 3  # sampling cadence, matched to MSWEP
CHUNK_STEPS = 48  # sampled timestamps computed and held in memory per iteration;
                  # ~0.85 GB peak RSS per timestep in a chunk (see module docstring)
TIME_CHUNK = 8  # zarr storage chunk size along time (1 day at 3-hourly)

OUTPUT_DIR = "/capstor/store/cscs/swissai/ab016/ltrentini/ESFM_zwd_era5"


def main():
    year = int(sys.argv[1])
    output_zarr = f"{OUTPUT_DIR}/zwd_era5_{year}.zarr"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    start = f"{year}-01-01"
    end = f"{year}-12-31T23:00"

    print(f"Opening WB2: {zio.WB2_DEFAULT}")
    wb2 = xr.open_zarr(zio.WB2_DEFAULT)
    z_sfc = zio.load_surface_geopotential(wb2)
    levels_hpa, pressure_pa = ascending_levels()

    chunk_span = pd.Timedelta(hours=STEP_HOURS * CHUNK_STEPS)
    chunk_starts = pd.date_range(start, end, freq=chunk_span)
    n_total = len(pd.date_range(start, end, freq=f"{STEP_HOURS}h"))
    print(f"{start} -> {end}, {n_total} timestamps every {STEP_HOURS}h, "
         f"in {len(chunk_starts)} chunks of up to {CHUNK_STEPS}")

    t0 = time.time()
    first_write = True
    for i, chunk_start in enumerate(chunk_starts):
        chunk_end = min(chunk_start + chunk_span - pd.Timedelta(hours=STEP_HOURS),
                        pd.Timestamp(end))
        # Slice the full contiguous hourly span first, then stride positionally.
        # WB2 stores one zarr chunk per hour, so selecting the 3-hourly steps via
        # a label list instead makes xarray fall back to a scattered-indexing path
        # that measured 5x slower for identical bytes read (see module docstring).
        sub = (wb2.sel(time=slice(chunk_start, chunk_end), level=levels_hpa)
                  .isel(time=slice(0, None, STEP_HOURS)))
        if sub.sizes["time"] == 0:
            continue

        # Load this chunk into memory: the dp integration below does in-place
        # level-by-level assignment, which xarray only supports on numpy-backed
        # (not dask-backed) arrays.
        q = sub["specific_humidity"].compute()
        t = sub["temperature"].compute()
        msl = sub["mean_sea_level_pressure"].compute()
        t2m = sub["2m_temperature"].compute()

        zwd = integrate_zwd(q, t, msl, z_sfc, t2m, pressure_pa)
        zwd = zwd.rename("zwd_era5").astype("float32")
        zwd.attrs = {"units": "mm", "long_name": "ZWD integrated from ERA5 (q, t, msl)"}
        ds_out = zwd.to_dataset()

        elapsed = time.time() - t0
        print(f"[{i + 1}/{len(chunk_starts)}] {sub.time.values[0]} -> {sub.time.values[-1]} "
             f"({sub.sizes['time']} steps, {elapsed:.0f}s elapsed)", flush=True)

        if first_write:
            encoding = {"zwd_era5": {
                "chunks": (TIME_CHUNK, wb2.sizes["latitude"], wb2.sizes["longitude"]),
                "dtype": "float32",
            }}
            ds_out.to_zarr(output_zarr, mode="w", encoding=encoding,
                           consolidated=False, zarr_version=2)
            first_write = False
        else:
            ds_out.to_zarr(output_zarr, mode="a", append_dim="time",
                           consolidated=False, zarr_version=2)

    zarr.consolidate_metadata(output_zarr)
    print(f"Done in {time.time() - t0:.0f}s: {output_zarr}")


if __name__ == "__main__":
    main()
