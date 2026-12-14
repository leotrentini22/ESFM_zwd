"""Numpy/xarray ZWD integration — the reference twin of ``utils/physics_zwd.py``.

The torch implementation in ``utils/physics_zwd.py`` is what runs inside the
training physics loss; this module is the numpy/xarray port used by every offline
analysis script.  The two must agree — ``tests/test_physics_zwd_parity.py`` pins
that, since the Step-1 and Step-2 analyses are only meaningful if the offline
integrator reproduces the one the loss actually used.

Integration is a direct per-level wet-refractivity sum in pressure coordinates
(no ``Tm``/IWV approximation); see ``scripts/postprocess/README.md`` for the
formulas.
"""

import numpy as np
import xarray as xr

# Shared with the torch twin rather than restated here, so the two integrators cannot
# drift apart numerically (zwdlib/__init__ puts the repo root on sys.path).
from utils.physics_constants import G, R_D, K1, K2, K2_PRIME, K3, T_LAPSE, EPS_W

# Aurora pressure levels [hPa]
PRESSURE_LEVELS_HPA = np.array(
    [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000],
    dtype=np.float64,
)
PRESSURE_LEVELS_PA = PRESSURE_LEVELS_HPA * 100.0


def ascending_levels():
    """Aurora levels sorted low->high pressure, as ``(levels_hpa, pressure_pa)``.

    The integrator requires ascending pressure; every caller needs this same pair.
    """
    order = np.argsort(PRESSURE_LEVELS_HPA)
    return PRESSURE_LEVELS_HPA[order], PRESSURE_LEVELS_PA[order]


def estimate_surface_pressure(mslp, z_sfc, t_sfc=None):
    """Estimate surface pressure [Pa] from MSLP and surface geopotential.

    Barometric/hypsometric formula ``Ps = MSLP * (1 - L*h/T0) ** (g/(Rd*L))``,
    with ``h = z_sfc / g`` the surface elevation [m], ``L`` the standard lapse
    rate and ``T0`` the mean column temperature (2m temperature when available,
    else 288.15 K).

    Args:
        mslp:  Mean sea level pressure [Pa].
        z_sfc: Surface geopotential [m^2/s^2].
        t_sfc: Optional 2m temperature [K] for a better ``T0``.
    """
    h = z_sfc / G
    T0 = t_sfc if t_sfc is not None else 288.15
    exponent = G / (R_D * T_LAPSE)
    return mslp * (1.0 - T_LAPSE * h / T0) ** exponent


def compute_dp(pressure_pa, surface_pressure, level_dim="level"):
    """Trapezoidal pressure-layer thicknesses dp [Pa], masked below the surface.

    Levels underground (``p > ps``) contribute zero.  The lowest above-surface
    level has its lower boundary clamped to ``ps`` so the partial layer between
    the surface and the next level up is recovered.

    Args:
        pressure_pa: 1D pressure levels [Pa], sorted ascending.
        surface_pressure: Surface pressure [Pa], broadcastable over lat/lon.
        level_dim: Name of the level dimension on the returned array.
    """
    n = len(pressure_pa)
    dp_vals = np.zeros(n)
    dp_vals[0]  = 0.5 * (pressure_pa[1] - pressure_pa[0])
    dp_vals[-1] = 0.5 * (pressure_pa[-1] - pressure_pa[-2])
    for k in range(1, n - 1):
        dp_vals[k] = 0.5 * (pressure_pa[k + 1] - pressure_pa[k - 1])

    coords = {level_dim: pressure_pa / 100.0}  # coord in hPa
    p_da = xr.DataArray(pressure_pa, dims=[level_dim], coords=coords)
    dp_da = xr.DataArray(dp_vals, dims=[level_dim], coords=coords)

    dp_masked = dp_da.where(p_da <= surface_pressure, other=0.0)

    # Extend the lowest above-surface level down to the actual surface pressure.
    for k in range(n - 1, -1, -1):
        is_lowest_above = (pressure_pa[k] <= surface_pressure)
        if k < n - 1:
            is_lowest_above = is_lowest_above & (pressure_pa[k + 1] > surface_pressure)
        if k == 0:
            upper_edge = pressure_pa[0] - 0.5 * (pressure_pa[1] - pressure_pa[0])
        else:
            upper_edge = 0.5 * (pressure_pa[k] + pressure_pa[k - 1])
        dp_adjusted = (surface_pressure - upper_edge).clip(min=0.0,
                                                           max=float(dp_vals[k]) * 2.0)
        dp_masked[{level_dim: k}] = xr.where(is_lowest_above, dp_adjusted,
                                             dp_masked[{level_dim: k}])
    return dp_masked


def compute_nwet_zwd(q, t, dp, pressure_pa, dim="level", k2=K2_PRIME):
    """ZWD [mm] via direct per-level wet-refractivity integration in p-coords.

    ``ZWD = 1e-6 * sum_level [ N_wet * (Rd * Tv) / (g * p) * dp ]``, times 1000 mm/m.
    Computing ``N_wet`` per level avoids the ``Tm`` approximation.

    Args:
        q: Specific humidity [kg/kg].
        t: Temperature [K].
        dp: Pressure layer thicknesses [Pa].
        pressure_pa: 1D pressure levels [Pa], sorted ascending.
        dim: Level dimension name.
        k2: Refractivity constant on the ``e/T`` term [K/hPa].  Defaults to the
            reduced :data:`~utils.physics_constants.K2_PRIME` (Davis et al. 1985),
            the constant that matches a GNSS ZWD defined as
            ``ZTD - ZHD(total surface pressure)`` -- see the long note in
            ``utils/physics_constants.py``. This is what the training physics loss
            (``utils/physics_zwd.py::physics_zwd_consistency``) has used
            unconditionally since 2026-09-10; the analysis in
            ``reference_offset.py`` showed the full :data:`~utils.physics_constants.K2`
            (Bevis et al. 1994) explains ~80-100% of the reference offset, i.e. it
            was mostly a convention mismatch, not signal. Pass ``K2`` explicitly
            only to reproduce a *pre-2026-09-10* result.
    """
    p_da = xr.DataArray(pressure_pa, dims=[dim], coords={dim: pressure_pa / 100.0})

    # Vapour pressure [hPa] for the refractivity constants.
    e_hpa = (q * p_da) / (EPS_W + (1.0 - EPS_W) * q) / 100.0

    n_wet = k2 * (e_hpa / t) + K3 * (e_hpa / t ** 2)   # wet refractivity [N-units]
    t_v = t * (1.0 + 0.608 * q)                        # virtual temperature [K]

    integrand = n_wet * (R_D * t_v) / (G * p_da) * dp
    return 1e-6 * integrand.sum(dim=dim) * 1000.0      # [mm]


def integrate_zwd(q, t, msl, z_sfc, t2m, pressure_pa, ps=None, k2=K2_PRIME):
    """13-level wet-refractivity ZWD [mm] for a single time (dims level, lat, lon).

    Thin wrapper over :func:`estimate_surface_pressure` + :func:`compute_dp` +
    :func:`compute_nwet_zwd`, so every caller uses the exact same integration
    path.  If ``ps`` is None the loss's MSLP+geopotential estimate is used.
    ``k2`` is forwarded to :func:`compute_nwet_zwd` -- see there for why it
    defaults to :data:`~utils.physics_constants.K2_PRIME`.
    """
    if ps is None:
        ps = estimate_surface_pressure(msl, z_sfc, t_sfc=t2m)
    dp = compute_dp(pressure_pa, ps, level_dim="level")
    return compute_nwet_zwd(q, t, dp, pressure_pa, dim="level", k2=k2)


def compute_zwd_integrated(ds, every_n=1, label="", z_sfc=None, k2=K2_PRIME):
    """Integrate ZWD [mm] over a whole prediction/target dataset.

    Dataset-level pipeline around :func:`integrate_zwd`: sniffs level and MSLP
    units, optionally subsamples ``init_time``, and reports progress.

    Args:
        ds: Dataset with specific_humidity, temperature, mean_sea_level_pressure.
        every_n: Use every N-th init_time.
        label: Label for logging.
        z_sfc: Surface geopotential [m^2/s^2].  Without it MSLP is used as the
            surface pressure, which overestimates ZWD over mountains.
        k2: Refractivity constant on the ``e/T`` term, forwarded to
            :func:`compute_nwet_zwd`.  Defaults to the reduced :data:`K2_PRIME`.

    Returns:
        xr.DataArray of integrated ZWD in mm.
    """
    prefix = f"[{label}] " if label else ""

    if every_n > 1:
        n_total = ds.sizes["init_time"]
        idx = np.arange(0, n_total, every_n)
        ds = ds.isel(init_time=idx)
        print(f"  {prefix}Subsampled: {n_total} -> {len(idx)} init_times (every {every_n})")

    q = ds["specific_humidity"]
    t = ds["temperature"]
    mslp = ds["mean_sea_level_pressure"]

    levels = ds.level.values.astype(np.float64)
    pressure_pa = levels if levels.max() > 2000 else levels * 100.0

    mslp_sample = float(mslp.isel(init_time=0, lead_time=0).mean())
    if mslp_sample < 2000:
        print(f"  {prefix}Converting MSL from hPa to Pa (mean={mslp_sample:.0f})")
        mslp = mslp * 100.0

    if z_sfc is not None:
        t2m = ds["2m_temperature"] if "2m_temperature" in ds else None
        ps = estimate_surface_pressure(mslp, z_sfc, t_sfc=t2m)
        print(f"  {prefix}Using estimated surface pressure "
              f"(mean={float(ps.isel(init_time=0, lead_time=0).mean()):.0f} Pa)")
    else:
        ps = mslp
        print(f"  {prefix}WARNING: No surface geopotential — using MSLP as surface pressure.")
        print(f"  {prefix}         This overestimates ZWD over mountains!")

    k2_note = "" if k2 == K2_PRIME else f", non-default k2={k2:.3f}"
    print(f"  {prefix}Computing integration (direct N_wet{k2_note})...", flush=True)
    dp = compute_dp(pressure_pa, ps, level_dim="level")
    zwd = compute_nwet_zwd(q, t, dp, pressure_pa, dim="level", k2=k2)

    print(f"  {prefix}Loading into memory...", flush=True)
    zwd = zwd.compute()
    zwd.attrs = {"units": "mm", "long_name": f"ZWD integrated ({label})"}
    return zwd
