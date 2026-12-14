"""Dataset opening, static-field loading and time alignment for ZWD analyses.

Centralises the bits every script needs from the same two archives (WeatherBench2
ERA5 and the ZWDX labels) so default paths and variable-name fallbacks live in
one place.
"""

import numpy as np
import xarray as xr

# Used here for reporting elevation from geopotential; single definition shared with
# the ZWD integrators (zwdlib/__init__ puts the repo root on sys.path).
from utils.physics_constants import G

WB2_DEFAULT = "/capstor/store/cscs/swissai/weatherbench/weatherbench2_original"
ZWDX_DEFAULT = "/capstor/store/cscs/swissai/ab016/ZWDX/era5/zwd_data_1h_lead_time.zarr"

# Surface geopotential goes by different names depending on the archive.
GEOPOTENTIAL_NAMES = ("geopotential_at_surface", "z", "orography")


def open_any(path):
    """Open a NetCDF or zarr store by extension."""
    return xr.open_dataset(path) if str(path).endswith(".nc") else xr.open_zarr(path)


def _as_dataset(source):
    return source if isinstance(source, xr.Dataset) else open_any(source)


def _static_slice(da, n_lat=None):
    """Drop any leading time dimension and optionally clip to the model's lat grid.

    Model prediction grids are WB2/ZWDX's 721-lat grid minus the -90 pole row, so
    static fields need slicing to ``n_lat`` before they broadcast against them.
    """
    for dim in ("time", "init_time"):
        if dim in da.dims:
            da = da.isel({dim: 0})
    if n_lat is not None:
        da = da.isel(latitude=slice(0, n_lat))
    return da.compute()


def load_surface_geopotential(source, n_lat=None, verbose=True):
    """Load surface geopotential [m^2/s^2] from a path or an open Dataset.

    Tries each name in :data:`GEOPOTENTIAL_NAMES`.  Returns None (with a warning)
    when none is present, so callers can fall back to using MSLP as ``ps``.
    """
    if source is None:
        return None
    ds = _as_dataset(source)
    for vname in GEOPOTENTIAL_NAMES:
        if vname in ds:
            z_sfc = _static_slice(ds[vname], n_lat)
            if verbose:
                z_val = float(z_sfc.mean())
                print(f"  Loaded '{vname}': mean={z_val:.0f} m²/s² "
                      f"(≈ {z_val / G:.0f} m elevation)")
            return z_sfc
    if verbose:
        print(f"  WARNING: No geopotential variable found. "
              f"Available: {list(ds.data_vars)}")
    return None


def load_land_mask(source, n_lat=None, threshold=0.5):
    """Boolean land mask from a ``land_sea_mask`` field (True = land)."""
    ds = _as_dataset(source)
    return _static_slice(ds["land_sea_mask"], n_lat).values > threshold


def hour_set(values):
    """Hour-resolution set of timestamps, for cheap cross-dataset membership tests."""
    return set(np.asarray(values).astype("datetime64[h]"))


def restrict_to_shared(candidate_times, *time_sets):
    """Keep only candidates present (at hour resolution) in every given time set.

    Args:
        candidate_times: Iterable of timestamps to filter.
        *time_sets: Sets built with :func:`hour_set`.
    """
    return [t for t in candidate_times
            if all(np.datetime64(t, "h") in s for s in time_sets)]
