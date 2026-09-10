"""Shared cartopy map panels and scatter subsampling.

All figures across the ZWD scripts go through :func:`map_panel`, so every map
uses the same downsampling rule.  That rule is *block averaging*: the earlier
per-script copies were split between averaging and ``[::2, ::2]`` decimation,
which aliases fine-scale structure (notably orography-driven banding in the
offset fields) instead of smoothing it.
"""

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np
import xarray as xr

COARSEN_ABOVE = 360   # block-average maps with more latitudes than this
COARSEN_FACTOR = 2


def add_map_features(ax, borders=True):
    """Coastlines (and optionally country borders) on a cartopy GeoAxes."""
    ax.coastlines(linewidth=0.5, color="0.3")
    if borders:
        ax.add_feature(cfeature.BORDERS, linewidth=0.3, edgecolor="0.4")


def add_map_axes(fig, subplot_spec):
    """Add a PlateCarree GeoAxes at ``subplot_spec`` (a GridSpec cell or index)."""
    return fig.add_subplot(subplot_spec, projection=ccrs.PlateCarree())


def _unpack(data, lat, lon):
    """Return ``(values, lat, lon)`` from a DataArray or an ndarray + coords."""
    if isinstance(data, xr.DataArray):
        lat = data.latitude.values if "latitude" in data.coords else data.coords[data.dims[0]].values
        lon = data.longitude.values if "longitude" in data.coords else data.coords[data.dims[1]].values
        return data.values, lat, lon
    if lat is None or lon is None:
        raise ValueError("lat and lon are required when data is a plain ndarray")
    return np.asarray(data), np.asarray(lat), np.asarray(lon)


def _block_mean(values, lat, lon, factor=COARSEN_FACTOR):
    """Average ``factor``x``factor`` blocks, trimming any ragged edge."""
    ny = (values.shape[0] // factor) * factor
    nx = (values.shape[1] // factor) * factor
    blocks = values[:ny, :nx].reshape(ny // factor, factor, nx // factor, factor)
    with np.errstate(invalid="ignore"):
        coarse = np.nanmean(blocks, axis=(1, 3))
    return (coarse,
            lat[:ny].reshape(-1, factor).mean(axis=1),
            lon[:nx].reshape(-1, factor).mean(axis=1))


def map_panel(ax, data, title, cmap, lat=None, lon=None, vmin=None, vmax=None,
              symmetric=False, borders=True, titlesize=None):
    """Draw a 2D lat/lon field on an existing cartopy GeoAxes.

    Args:
        ax: A PlateCarree GeoAxes (see :func:`add_map_axes`).
        data: 2D DataArray with latitude/longitude coords, or a plain ndarray.
        title: Panel title.
        cmap: Colormap name.
        lat, lon: Required only when ``data`` is a plain ndarray.
        vmin, vmax: Colour limits.
        symmetric: Centre the scale on zero using ``vmin = -vmax``.
    """
    values, lat, lon = _unpack(data, lat, lon)
    if symmetric and vmax is not None:
        vmin = -vmax
    if len(lat) > COARSEN_ABOVE:
        values, lat, lon = _block_mean(values, lat, lon)

    im = ax.pcolormesh(lon, lat, values, cmap=cmap, vmin=vmin, vmax=vmax,
                       transform=ccrs.PlateCarree(), shading="nearest", rasterized=True)
    add_map_features(ax, borders=borders)
    ax.set_title(title, fontsize=titlesize)
    ax.figure.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
    return im


def symmetric_vmax(field, floor=0.1, quantile=0.98):
    """Robust symmetric colour limit for a signed field, ignoring outliers."""
    if isinstance(field, xr.DataArray):
        lo, hi = float(field.quantile(1.0 - quantile)), float(field.quantile(quantile))
    else:
        lo = float(np.nanquantile(field, 1.0 - quantile))
        hi = float(np.nanquantile(field, quantile))
    return max(abs(lo), abs(hi), floor)


def subsample_scatter(x, y, max_pts=200_000, seed=42, extra=None):
    """Flatten, drop non-finite pairs and subsample for a scatter plot.

    Args:
        x, y: Arrays of equal shape.
        max_pts: Cap on the number of plotted points.
        seed: RNG seed, so figures are reproducible.
        extra: Optional array sampled with the same indices (e.g. a land mask
            used to colour the points).

    Returns:
        ``(x, y)``, or ``(x, y, extra)`` when ``extra`` is given.
    """
    xf, yf = np.asarray(x).ravel(), np.asarray(y).ravel()
    valid = np.isfinite(xf) & np.isfinite(yf)
    idx = np.where(valid)[0]
    if len(idx) > max_pts:
        idx = np.random.default_rng(seed).choice(idx, max_pts, replace=False)
    if extra is None:
        return xf[idx], yf[idx]
    return xf[idx], yf[idx], np.asarray(extra).ravel()[idx]
