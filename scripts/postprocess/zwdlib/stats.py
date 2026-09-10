"""Cos(lat)-weighted spatial statistics shared by the ZWD analysis scripts.

The cos(lat) weighting mirrors the latitude weighting used by the training loss,
so offline numbers are comparable with what was optimised.
"""

import numpy as np
import xarray as xr


def _weights(field2d, lat, mask=None):
    """cos(lat) weights broadcast over ``field2d``, plus the valid-point mask."""
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, field2d.shape[1]))
    valid = np.isfinite(field2d)
    if mask is not None:
        valid = valid & mask
    return w, valid


def cos_weighted_mean(field2d, lat, mask=None):
    """cos(lat)-weighted spatial mean, matching the loss's latitude weighting."""
    w, valid = _weights(field2d, lat, mask)
    if not valid.any():
        return float("nan")
    return float(np.sum(field2d[valid] * w[valid]) / np.sum(w[valid]))


def cos_weighted_rmse(field2d, lat, mask=None):
    """cos(lat)-weighted RMS of a difference field."""
    w, valid = _weights(field2d, lat, mask)
    if not valid.any():
        return float("nan")
    return float(np.sqrt(np.sum((field2d[valid] ** 2) * w[valid]) / np.sum(w[valid])))


def spatial_corr(a, b, mask=None, min_points=100):
    """Pearson correlation between two flattened fields, optionally masked."""
    f = np.isfinite(a) & np.isfinite(b)
    if mask is not None:
        f = f & mask
    if f.sum() < min_points:
        return float("nan")
    return float(np.corrcoef(a[f], b[f])[0, 1])


def region_stats(field, lat, latmask=None, spatialmask=None):
    """``{"bias_mm", "rmse_mm"}`` for a difference field over an optional region.

    Args:
        field: 2D difference field [mm].
        lat: 1D latitudes [deg], matching ``field``'s first axis.
        latmask: Optional 1D bool mask over latitude (e.g. a tropics band).
        spatialmask: Optional 2D bool mask (e.g. land, high terrain).
    """
    m2d = None
    if latmask is not None:
        m2d = np.broadcast_to(latmask[:, None], field.shape)
    if spatialmask is not None:
        m2d = spatialmask if m2d is None else (m2d & spatialmask)
    return {"bias_mm": cos_weighted_mean(field, lat, m2d),
            "rmse_mm": cos_weighted_rmse(field, lat, m2d)}


def error_stats(source, target):
    """Unweighted bias/RMSE/STD/correlation between two aligned DataArrays."""
    diff = source - target
    return {"bias": float(diff.mean()),
            "rmse": float(np.sqrt((diff ** 2).mean())),
            "std":  float(diff.std()),
            "corr": float(xr.corr(source, target))}
