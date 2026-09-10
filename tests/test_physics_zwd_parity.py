"""The torch ZWD integrator used by the training loss must match the numpy one.

``utils/physics_zwd.py`` (torch, runs inside the physics loss) and
``scripts/postprocess/zwdlib/physics.py`` (numpy/xarray, used by every offline
analysis) are hand-maintained twins: the torch ``_layer_thickness`` is a
vectorised rewrite of the numpy ``compute_dp`` loop.  The Step-1 reference-offset
and Step-2c model-comparison results are only interpretable if the offline
integrator reproduces the one the loss actually optimised, so this pins them
together.

Run:  conda activate zarr_env && python -m pytest tests/test_physics_zwd_parity.py
"""

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "postprocess"))

# ``utils.physics_zwd`` imports esfm.normalisation at module level, which drags in
# the full model stack (huggingface_hub etc.).  The functions under test never call
# it, so stub the module rather than requiring the training environment.
if "esfm.normalisation" not in sys.modules:
    _esfm = sys.modules.setdefault("esfm", types.ModuleType("esfm"))
    _norm = types.ModuleType("esfm.normalisation")
    _norm.unnormalise_surf_var = lambda *a, **k: None
    _norm.unnormalise_atmos_var = lambda *a, **k: None
    sys.modules["esfm.normalisation"] = _norm
    _esfm.normalisation = _norm

from utils import physics_zwd as tzwd            # noqa: E402  (torch twin)
from zwdlib import physics as nzwd               # noqa: E402  (numpy twin)

H, W = 8, 12


def _random_state(seed=0):
    """Plausible q/T/MSLP/orography fields on the 13 Aurora levels."""
    rng = np.random.default_rng(seed)
    levels_hpa, pressure_pa = nzwd.ascending_levels()
    L = len(levels_hpa)

    # q decreasing with height, T increasing towards the surface.
    q_profile = 2e-5 * np.exp(np.linspace(0, 6, L))          # ~2e-5 -> 8e-3 kg/kg
    q = q_profile[:, None, None] * rng.uniform(0.5, 1.5, (L, H, W))
    t_profile = np.linspace(215.0, 291.0, L)
    t = t_profile[:, None, None] + rng.uniform(-6, 6, (L, H, W))
    msl = rng.uniform(98_000.0, 103_000.0, (H, W))
    t2m = rng.uniform(250.0, 305.0, (H, W))
    return levels_hpa, pressure_pa, q, t, msl, t2m


def _orography(kind, seed=0):
    """Surface geopotential [m^2/s^2]: flat, mountainous, or a mix."""
    rng = np.random.default_rng(seed + 100)
    if kind == "sea_level":
        elev = np.zeros((H, W))
    elif kind == "high_terrain":
        elev = rng.uniform(2000.0, 5000.0, (H, W))
    else:  # mixed — exercises the underground-level mask across the grid
        elev = rng.uniform(0.0, 5000.0, (H, W))
    return elev * nzwd.G


def _numpy_zwd(levels_hpa, pressure_pa, q, t, msl, t2m, z_sfc, k2=None):
    coords = {"level": levels_hpa,
              "latitude": np.arange(H, dtype=float),
              "longitude": np.arange(W, dtype=float)}
    dims3 = ("level", "latitude", "longitude")
    dims2 = ("latitude", "longitude")
    surf_coords = {k: coords[k] for k in dims2}
    return nzwd.integrate_zwd(
        xr.DataArray(q, dims=dims3, coords=coords),
        xr.DataArray(t, dims=dims3, coords=coords),
        xr.DataArray(msl, dims=dims2, coords=surf_coords),
        xr.DataArray(z_sfc, dims=dims2, coords=surf_coords),
        xr.DataArray(t2m, dims=dims2, coords=surf_coords),
        pressure_pa,
        k2=nzwd.K2 if k2 is None else k2,
    ).transpose(*dims3[1:]).values


def _torch_zwd(pressure_pa, q, t, msl, t2m, z_sfc, k2=None):
    to_t = lambda a: torch.as_tensor(a, dtype=torch.float64)
    ps = tzwd.estimate_surface_pressure(to_t(msl), to_t(z_sfc), t_sfc=to_t(t2m))
    return tzwd.compute_zwd_mm(to_t(q), to_t(t), to_t(pressure_pa), ps,
                               k2=tzwd.K2 if k2 is None else k2).numpy()


def test_constants_match():
    """Drift in the shared physical constants silently changes the loss."""
    for name in ("G", "R_D", "K1", "K2", "K2_PRIME", "K3", "T_LAPSE", "EPS_W"):
        assert getattr(nzwd, name) == getattr(tzwd, name), f"{name} differs between twins"


def test_constants_are_bevis_1994():
    """The refractivity coefficients must be Bevis (1994), matching NGL processing.

    The ZWDX labels are produced by NGL, whose documented processing
    (geodesy.unr.edu/gps/ngl.acn.txt) uses Bevis. Integrating against those labels
    with anyone else's coefficients -- Rueger (2002) "best average" was used here
    until 2026-09-01 -- scores the model against a different definition of ZWD than
    the one in the data. NGL quotes SI (K/Pa, K^2/Pa); we work in K/hPa, so these are
    the NGL numbers times 100. The old Rueger values are named explicitly so a
    revert shows up as this test failing rather than as a silent drift.
    """
    assert nzwd.K1 == pytest.approx(77.6), "k1 must be Bevis 0.776 K/Pa (was Rueger 77.6890)"
    assert nzwd.K2 == pytest.approx(70.4), "k2 must be Bevis 0.704 K/Pa (was Rueger 71.295)"
    assert nzwd.K3 == pytest.approx(373900.0), "k3 must be Bevis 3739.0 K^2/Pa (was Rueger 375463.0)"


def test_reduced_k2_definition():
    """k2' = k2 - (Mw/Md)*k1, the Davis et al. (1985) constant for a ZTD-ZHD label.

    Pinned by formula rather than as a second literal, so that changing k1 or k2
    cannot leave a stale k2' behind -- that silent mismatch is the whole reason it is
    derived. Also pinned numerically: the ~22 vs ~70 distinction is the point of the
    constant, and a typo leaving K2_PRIME near 70 would do nothing at all.
    """
    assert nzwd.K2_PRIME == nzwd.K2 - nzwd.EPS_W * nzwd.K1

    # Bevis: 70.4 - 0.622*77.6 = 22.133. Band is tight enough to exclude the Rueger
    # k2' of 22.97, which is what this file asserted before the 2026-09-01 swap.
    assert nzwd.K2_PRIME == pytest.approx(22.13, abs=0.01), (
        f"K2_PRIME={nzwd.K2_PRIME}; Bevis k2' is 22.13 (Rueger's was 22.97)")

    # Mw/Md = 18.0152/28.9644 = 0.621977; 0.622 agrees to 4 s.f. Guard the rounding so
    # nobody sharpens EPS_W here without noticing it also moves the vapour pressure.
    assert nzwd.EPS_W == pytest.approx(18.0152 / 28.9644, abs=5e-5)


def test_bevis_lowers_zwd_by_half_a_percent_vs_rueger(monkeypatch):
    """The Rueger -> Bevis swap must move ZWD by the predicted ~0.46 %, no more.

    This is the sanity check on the swap itself. Both coefficient sets are physically
    reasonable, so a bug here does not produce absurd ZWD -- it produces slightly
    wrong ZWD, which nothing else would catch. The expected size is analytic: the wet
    integrand is proportional to (k2 + k3/Tm), so the ratio is

        (70.4 + 373900/Tm) / (71.295 + 375463/Tm) = 0.9954 at Tm = 270 K

    i.e. -0.46 %, about -0.5 mm on a ~118 mm global-mean ZWD. Tm only moves this in
    the fourth decimal over any realistic 250-290 K, hence the tight band.

    Note this is an internal consistency check, NOT a validation against NGL: the
    repo has no NGL IWV product to compare against, and no ZWD->IWV conversion (the
    Tm/IWV route in scripts/postprocess/README.md is documentation only). Both
    integrators go straight from (q, T, p) to ZWD.
    """
    levels_hpa, pressure_pa, q, t, msl, t2m = _random_state(seed=7)
    z_sfc = _orography("mixed", seed=7)

    bevis = _numpy_zwd(levels_hpa, pressure_pa, q, t, msl, t2m, z_sfc)

    # k3 is read from the module inside the integrator, so the old value has to be
    # patched in; k2 is a plain argument.
    monkeypatch.setattr(nzwd, "K3", 375463.0)
    rueger = _numpy_zwd(levels_hpa, pressure_pa, q, t, msl, t2m, z_sfc, k2=71.295)

    frac = (bevis / rueger).mean()
    assert 0.995 < frac < 0.996, (
        f"Bevis/Rueger ZWD ratio {frac:.5f}, expected ~0.9954 (-0.46 %)")


@pytest.mark.parametrize("terrain", ["sea_level", "high_terrain", "mixed"])
def test_zwd_integrators_agree(terrain):
    """Both integrators must return the same ZWD field over any orography."""
    levels_hpa, pressure_pa, q, t, msl, t2m = _random_state(seed=0)
    z_sfc = _orography(terrain, seed=0)

    zwd_np = _numpy_zwd(levels_hpa, pressure_pa, q, t, msl, t2m, z_sfc)
    zwd_pt = _torch_zwd(pressure_pa, q, t, msl, t2m, z_sfc)

    assert np.all(np.isfinite(zwd_np)), "numpy integrator produced non-finite ZWD"
    assert np.all(zwd_np > 0), "ZWD should be strictly positive for humid columns"
    np.testing.assert_allclose(zwd_pt, zwd_np, rtol=1e-9, atol=1e-9)


def test_reduced_k2_agrees_across_twins_and_lowers_zwd():
    """The k2' option must stay in parity, and must cut ZWD by a few percent.

    The magnitude check is the one that matters scientifically: the whole question is
    whether the convention is worth a few mm on a ~7 mm offset, so pin the ~3-4 % band
    rather than only the twin agreement.
    """
    levels_hpa, pressure_pa, q, t, msl, t2m = _random_state(seed=3)
    z_sfc = _orography("mixed", seed=3)

    full_np = _numpy_zwd(levels_hpa, pressure_pa, q, t, msl, t2m, z_sfc)
    red_np = _numpy_zwd(levels_hpa, pressure_pa, q, t, msl, t2m, z_sfc, k2=nzwd.K2_PRIME)
    red_pt = _torch_zwd(pressure_pa, q, t, msl, t2m, z_sfc, k2=tzwd.K2_PRIME)

    np.testing.assert_allclose(red_pt, red_np, rtol=1e-9, atol=1e-9)
    frac = (red_np / full_np).mean()
    assert 0.96 < frac < 0.98, f"reduced k2 changed ZWD by {100 * (1 - frac):.2f} %"


def test_full_k2_remains_the_default():
    """Every published result used full k2; the option must not change the default."""
    levels_hpa, pressure_pa, q, t, msl, t2m = _random_state(seed=4)
    z_sfc = _orography("mixed", seed=4)
    explicit = _numpy_zwd(levels_hpa, pressure_pa, q, t, msl, t2m, z_sfc, k2=nzwd.K2)
    default = _numpy_zwd(levels_hpa, pressure_pa, q, t, msl, t2m, z_sfc)
    np.testing.assert_array_equal(default, explicit)


def test_surface_pressure_estimates_agree():
    """The shared barometric surface-pressure step must match too."""
    _, _, _, _, msl, t2m = _random_state(seed=1)
    z_sfc = _orography("mixed", seed=1)

    coords = {"latitude": np.arange(H, dtype=float), "longitude": np.arange(W, dtype=float)}
    dims = ("latitude", "longitude")
    ps_np = nzwd.estimate_surface_pressure(
        xr.DataArray(msl, dims=dims, coords=coords),
        xr.DataArray(z_sfc, dims=dims, coords=coords),
        t_sfc=xr.DataArray(t2m, dims=dims, coords=coords),
    ).values
    ps_pt = tzwd.estimate_surface_pressure(
        torch.as_tensor(msl, dtype=torch.float64),
        torch.as_tensor(z_sfc, dtype=torch.float64),
        t_sfc=torch.as_tensor(t2m, dtype=torch.float64),
    ).numpy()

    np.testing.assert_allclose(ps_pt, ps_np, rtol=1e-12, atol=1e-9)


def test_zwd_responds_to_terrain():
    """Guards against a mask that silently ignores ps: mountains must cut ZWD."""
    levels_hpa, pressure_pa, q, t, msl, t2m = _random_state(seed=2)
    flat = _numpy_zwd(levels_hpa, pressure_pa, q, t, msl, t2m, _orography("sea_level"))
    high = _numpy_zwd(levels_hpa, pressure_pa, q, t, msl, t2m, _orography("high_terrain"))
    assert high.mean() < flat.mean(), "masking underground levels should reduce ZWD"
