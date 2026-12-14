"""Shared region / latitude-band definitions for the ZWD offline analyses.

Building these masks involves enough judgment calls -- the Antarctica cutoff, the
elevation-band edges -- that duplicating them per script risks two analyses silently
using different regions for a name that reads the same. Single source of truth
instead; ``reference_offset.py`` and ``seasonal_offset.py`` both import this.
"""

import numpy as np

# Elevation bands over non-Antarctic land. The aggregate ">1000 m" number cannot
# answer where to put a training mask's threshold: if the bias is concentrated
# above ~2000 m then a 2000 m cut removes it while keeping nearly every GNSS
# station (only 3 % sit above 2000 m, vs 14 % above 1000 m), and the choice is
# free. If the 1000-2000 m band is just as biased, it is a real trade-off between
# a clean constraint and observational coverage. Measure, do not assume.
ELEV_BANDS_M = {
    "elev_0-500m": (0.0, 500.0), "elev_500-1000m": (500.0, 1000.0),
    "elev_1000-2000m": (1000.0, 2000.0), "elev_2000-3000m": (2000.0, 3000.0),
    "elev_>3000m": (3000.0, 1e9),
}

LAT_BANDS_DEG = {
    "tropics |lat|<30": (0.0, 30.0),
    "mid 30-60": (30.0, 60.0),
    "high >60": (60.0, 90.001),
}


def build_spatial_regions(lat, elev, land, antarctica_lat=-60.0):
    """2D spatial region masks (broadcastable over lon), keyed by name.

    ``antarctica`` and ``highterr`` (elevation > 1000 m) overlap heavily -- most of
    the East Antarctic plateau is >1000 m -- so land is split three ways on
    (Antarctica, elevation) to read the two effects apart: ``land_lowterr_ex_ant``
    is the cleanest sample (no ice sheet, no orography); ``land_highterr_ex_ant`` is
    high terrain that is *not* Antarctica.

    Returns:
        ``(regions, extra)`` where ``regions`` maps name -> 2D bool mask or ``None``
        (meaning "no spatial restriction", for ``region_stats(..., spatialmask=None)``),
        and ``extra`` is a dict with the ``land_ex_ant`` / ``antarctica`` / ``highterr``
        / ``elev_masks`` masks callers may need directly (e.g. for a land-area-share
        table).
    """
    south = (lat <= antarctica_lat)[:, None]
    land_ex_ant = land & ~south
    antarctica = land & south
    highterr = elev > 1000.0
    land_lowterr_ex_ant = land_ex_ant & ~highterr
    land_highterr_ex_ant = land_ex_ant & highterr
    elev_masks = {n: land_ex_ant & (elev > lo) & (elev <= hi)
                  for n, (lo, hi) in ELEV_BANDS_M.items()}

    regions = {
        "global": None,
        "land": land,
        "land_ex_antarctica": land_ex_ant,
        "land_lowterr_ex_ant": land_lowterr_ex_ant,
        "land_highterr_ex_ant": land_highterr_ex_ant,
        "antarctica": antarctica,
        **elev_masks,
        "ocean": ~land,
        "high_terrain_>1000m": highterr,
    }
    extra = {"land_ex_ant": land_ex_ant, "antarctica": antarctica,
             "highterr": highterr, "elev_masks": elev_masks}
    return regions, extra


def lat_band_masks(lat):
    """1D-over-latitude bands (e.g. for ``region_stats(..., latmask=...)``)."""
    return {name: (np.abs(lat) >= lo) & (np.abs(lat) < hi)
            for name, (lo, hi) in LAT_BANDS_DEG.items()}
