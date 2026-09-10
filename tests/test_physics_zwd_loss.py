"""End-to-end checks on the ZWD physics penalty term used during training.

``utils.physics_zwd.physics_zwd_consistency`` is what ``utils/losses.py`` adds to
the training loss (``physics/zwd_consistency``).  These tests exercise that
function itself — not just the integration kernels covered by
``test_physics_zwd_parity.py`` — and cross-check the ZWD it integrates internally
against the offline integrator in ``scripts/postprocess/zwdlib/physics.py``.

Run:  conda activate zarr_env && python -m pytest tests/test_physics_zwd_loss.py
"""

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import xarray as xr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "postprocess"))

# See test_physics_zwd_parity.py: stub the model-stack import so the loss term can
# be tested outside the training container.  preds_normalised=False is used
# throughout, so the stubbed functions are never actually called.
if "esfm.normalisation" not in sys.modules:
    _esfm = sys.modules.setdefault("esfm", types.ModuleType("esfm"))
    _norm = types.ModuleType("esfm.normalisation")
    _norm.unnormalise_surf_var = lambda *a, **k: None
    _norm.unnormalise_atmos_var = lambda *a, **k: None
    sys.modules["esfm.normalisation"] = _norm
    _esfm.normalisation = _norm

from utils.physics_zwd import physics_zwd_consistency          # noqa: E402
from zwdlib import physics as nzwd                             # noqa: E402
from zwdlib.stats import cos_weighted_mean                     # noqa: E402

B, T, H, W = 2, 1, 10, 16
LAT = np.linspace(80.0, -80.0, H)
LON = np.linspace(0.0, 337.5, W)


def _land_mask(seed=7):
    """Latitude-dependent land mask — the case where NaN-masking would go wrong."""
    rng = np.random.default_rng(seed)
    land = rng.random((H, W)) > 0.5
    land[np.abs(LAT) > 60, :] = False      # no land at high latitude
    land[np.abs(LAT) < 15, :] = True       # all land in the deep tropics
    return land


def _batch(zwd_value=None, seed=0, requires_grad=False, drop=None, land=None):
    """A minimal pred_batch: only the attributes the penalty term reads."""
    rng = np.random.default_rng(seed)
    levels_hpa = nzwd.PRESSURE_LEVELS_HPA          # descending-in-height order as configured
    L = len(levels_hpa)

    q_np = 2e-5 * np.exp(np.linspace(0, 6, L))[None, None, :, None, None] * \
        rng.uniform(0.5, 1.5, (B, T, L, H, W))
    t_np = np.linspace(215.0, 291.0, L)[None, None, :, None, None] + \
        rng.uniform(-5, 5, (B, T, L, H, W))
    msl_np = rng.uniform(98_000.0, 103_000.0, (B, T, H, W))
    t2m_np = rng.uniform(250.0, 305.0, (B, T, H, W))
    z_np = rng.uniform(0.0, 3000.0, (H, W)) * nzwd.G

    def tt(a):
        return torch.tensor(a, dtype=torch.float64, requires_grad=requires_grad)

    surf = {"msl": tt(msl_np), "2t": tt(t2m_np),
            "zwd": tt(np.full((B, T, H, W), zwd_value if zwd_value is not None else 0.0))}
    atmos = {"q": tt(q_np), "t": tt(t_np)}
    for key in (drop or []):
        surf.pop(key, None)
        atmos.pop(key, None)

    static = {"z": torch.tensor(z_np, dtype=torch.float64)}
    if land is not None:
        static["lsm"] = torch.tensor(land.astype(float), dtype=torch.float64)

    batch = SimpleNamespace(
        surf_vars=surf,
        atmos_vars=atmos,
        static_vars=static,
        metadata=SimpleNamespace(
            locations={}, scales={"zwd": 1.0},
            atmos_levels=tuple(float(x) for x in levels_hpa),
            lat=torch.tensor(LAT, dtype=torch.float64),
        ),
    )
    return batch, (levels_hpa, q_np, t_np, msl_np, t2m_np, z_np)


def _offline_zwd(levels_hpa, q_np, t_np, msl_np, t2m_np, z_np):
    """Same columns through the offline integrator, as [B, T, H, W] mm.

    Passes ``k2=nzwd.K2_PRIME`` to match ``physics_zwd_consistency``, which always
    integrates with the reduced constant (see utils/physics_zwd.py).
    """
    levels_sorted, pressure_pa = nzwd.ascending_levels()
    order = np.argsort(levels_hpa)
    coords = {"level": levels_sorted, "latitude": LAT, "longitude": LON}
    dims3, dims2 = ("level", "latitude", "longitude"), ("latitude", "longitude")
    surf_coords = {k: coords[k] for k in dims2}

    out = np.empty((B, T, H, W))
    for b in range(B):
        for t_i in range(T):
            out[b, t_i] = nzwd.integrate_zwd(
                xr.DataArray(q_np[b, t_i][order], dims=dims3, coords=coords),
                xr.DataArray(t_np[b, t_i][order], dims=dims3, coords=coords),
                xr.DataArray(msl_np[b, t_i], dims=dims2, coords=surf_coords),
                xr.DataArray(z_np, dims=dims2, coords=surf_coords),
                xr.DataArray(t2m_np[b, t_i], dims=dims2, coords=surf_coords),
                pressure_pa,
                k2=nzwd.K2_PRIME,
            ).transpose(*dims2).values
    return out


def test_penalty_term_returns_expected_keys():
    """The loss reads exactly these two keys (see utils/losses.py)."""
    batch, _ = _batch()
    out = physics_zwd_consistency(batch, preds_normalised=False)
    assert set(out) == {"consistency", "bias_mm"}
    assert torch.isfinite(out["consistency"]) and torch.isfinite(out["bias_mm"])


def test_penalty_term_disabled_when_vars_missing():
    """Runs without a zwd/q/t/msl head must switch the term off, not crash."""
    for missing in ("zwd", "msl", "q", "t"):
        batch, _ = _batch(drop=[missing])
        assert physics_zwd_consistency(batch, preds_normalised=False) is None


def test_integrated_zwd_matches_offline_integrator():
    """The ZWD the penalty integrates internally == the offline analysis ZWD.

    With zwd_pred = 0 and latitude weighting off, bias_mm is just the mean of the
    internally integrated field, so it can be compared directly.
    """
    batch, raw = _batch(zwd_value=0.0, seed=1)
    out = physics_zwd_consistency(batch, preds_normalised=False,
                                  latitude_weight_enabled=False)
    offline = _offline_zwd(*raw)

    assert np.all(offline > 0), "sanity: offline ZWD should be positive"
    np.testing.assert_allclose(float(out["bias_mm"]), offline.mean(), rtol=1e-9)
    # consistency is |residual|; with zwd_pred = 0 and zwd_scale = 1 it is |ZWD|.
    np.testing.assert_allclose(float(out["consistency"]), np.abs(offline).mean(), rtol=1e-9)


def test_latitude_weighting_matches_offline_cos_weighting():
    """The loss's cos(lat) weighting must equal the analysis cos_weighted_mean."""
    batch, raw = _batch(zwd_value=0.0, seed=2)
    out = physics_zwd_consistency(batch, preds_normalised=False,
                                  latitude_weight_enabled=True)
    offline = _offline_zwd(*raw)

    per_field = [cos_weighted_mean(offline[b, t_i], LAT)
                 for b in range(B) for t_i in range(T)]
    np.testing.assert_allclose(float(out["bias_mm"]), np.mean(per_field), rtol=1e-9)


def test_bias_is_signed_and_tracks_the_zwd_head():
    """bias_mm = integrated - predicted, so raising the zwd head lowers it 1:1."""
    _, raw = _batch(zwd_value=0.0, seed=3)
    offline_mean = _offline_zwd(*raw).mean()

    for head in (0.0, 20.0, 200.0):
        batch, _ = _batch(zwd_value=head, seed=3)
        out = physics_zwd_consistency(batch, preds_normalised=False,
                                      latitude_weight_enabled=False)
        np.testing.assert_allclose(float(out["bias_mm"]), offline_mean - head, rtol=1e-9)


def test_zwd_scale_normalises_the_loss_term():
    """consistency is divided by the zwd normalisation scale, bias_mm is not."""
    batch, _ = _batch(zwd_value=0.0, seed=4)
    base = physics_zwd_consistency(batch, preds_normalised=False)

    scaled, _ = _batch(zwd_value=0.0, seed=4)
    scaled.metadata.scales = {"zwd": 4.0}
    out = physics_zwd_consistency(scaled, preds_normalised=False)

    np.testing.assert_allclose(float(out["consistency"]),
                               float(base["consistency"]) / 4.0, rtol=1e-12)
    np.testing.assert_allclose(float(out["bias_mm"]), float(base["bias_mm"]), rtol=1e-12)


def test_offset_defaults_to_zero_and_does_not_move_existing_runs():
    """Regression guard: offset_mm=0.0 (the default) must be bit-identical to omitting it.

    Every run trained before the offset knob existed relies on this, so a change of
    default here would silently invalidate the whole Step-1/2c/3 comparison set.
    """
    batch, _ = _batch(zwd_value=30.0, seed=11)
    implicit = physics_zwd_consistency(batch, preds_normalised=False)
    batch2, _ = _batch(zwd_value=30.0, seed=11)
    explicit = physics_zwd_consistency(batch2, preds_normalised=False, offset_mm=0.0)

    assert float(implicit["consistency"]) == float(explicit["consistency"])
    assert float(implicit["bias_mm"]) == float(explicit["bias_mm"])


def test_offset_retargets_the_constraint_to_the_reference_offset():
    """The loss must be minimised where (integrated - predicted) == offset_mm, not 0.

    This is the Run-A change: with the zwd head supervised to ZWDX and q supervised to
    ERA5, the residual sits at r = I(q_ERA5) - ZWDX = +3.66 mm on land when the MAE loss
    is satisfied. Targeting 0 makes the two losses fight over that constant; targeting r
    removes it from the fight.
    """
    r = 3.66

    def _batch_at_offset():
        """A batch whose residual is exactly r in *every* cell.

        The head has to be set per-cell (zwd_int - r), not to a constant: with a
        constant head the residual inherits the integral's full spatial spread
        (~19 mm here), which would swamp a 3.66 mm translation.
        """
        batch, raw = _batch(zwd_value=0.0, seed=12)
        batch.surf_vars["zwd"] = torch.tensor(_offline_zwd(*raw) - r,
                                              dtype=torch.float64)
        return batch

    without = physics_zwd_consistency(_batch_at_offset(), preds_normalised=False,
                                      latitude_weight_enabled=False)
    with_offset = physics_zwd_consistency(_batch_at_offset(), preds_normalised=False,
                                          latitude_weight_enabled=False, offset_mm=r)

    # Untargeted, the constraint sees a full r-sized violation it would drive into q.
    np.testing.assert_allclose(float(without["bias_mm"]), r, rtol=1e-9)
    np.testing.assert_allclose(float(without["consistency"]), r, rtol=1e-9)
    # Retargeted, the very same state is satisfied -- nothing left to push into q.
    assert float(with_offset["consistency"]) == pytest.approx(0.0, abs=1e-9)


def test_offset_does_not_change_the_reported_bias_diagnostic():
    """bias_mm must stay the *unshifted* residual whatever offset_mm is.

    The stability criterion for the restabilisation runs is sd(zwd_bias_mm) against the
    ~0.73 mm batch-noise floor, and those reference numbers were measured without an
    offset. If the offset leaked into bias_mm the criterion would silently change
    meaning between runs.
    """
    for offset in (0.0, 3.66, -2.0):
        batch, _ = _batch(zwd_value=25.0, seed=13)
        out = physics_zwd_consistency(batch, preds_normalised=False, offset_mm=offset)
        reference, _ = _batch(zwd_value=25.0, seed=13)
        ref = physics_zwd_consistency(reference, preds_normalised=False)
        np.testing.assert_allclose(float(out["bias_mm"]), float(ref["bias_mm"]),
                                   rtol=1e-12)


def test_offset_shifts_the_residual_by_exactly_the_offset():
    """consistency(offset) equals the mean |residual - offset|, i.e. a pure translation."""
    batch, _ = _batch(zwd_value=0.0, seed=14)
    raw = _offline_zwd(*_batch(zwd_value=0.0, seed=14)[1])
    scale = 5.0
    batch.metadata.scales = {"zwd": scale}

    offset = 7.0
    out = physics_zwd_consistency(batch, preds_normalised=False,
                                  latitude_weight_enabled=False, offset_mm=offset)
    expected = np.abs(raw - offset).mean() / scale
    np.testing.assert_allclose(float(out["consistency"]), expected, rtol=1e-6)


@pytest.mark.parametrize("detach", [False, True])
def test_detach_controls_where_gradient_flows(detach):
    """The phys vs phys_detach distinction: detach must freeze the zwd head only.

    detach_zwd_pred=False -> gradient reaches q *and* zwd (the shortcut variant).
    detach_zwd_pred=True  -> gradient reaches q only, isolating q debiasing.
    """
    batch, _ = _batch(zwd_value=50.0, seed=5, requires_grad=True)
    out = physics_zwd_consistency(batch, preds_normalised=False,
                                  detach_zwd_pred=detach)
    out["consistency"].backward()

    q_grad = batch.atmos_vars["q"].grad
    zwd_grad = batch.surf_vars["zwd"].grad

    assert q_grad is not None and torch.any(q_grad != 0), "q must always receive gradient"
    if detach:
        assert zwd_grad is None or torch.all(zwd_grad == 0), \
            "detach_zwd_pred=True must not train the zwd head"
    else:
        assert zwd_grad is not None and torch.any(zwd_grad != 0), \
            "detach_zwd_pred=False must train the zwd head too"


def test_reduction_change_does_not_move_existing_runs():
    """Regression: the weighted-mean reduction must reproduce the old nanmean form.

    The reduction was rewritten from ``(diff * w).nanmean()`` to ``sum(f*w)/sum(w)``
    so a land mask can be applied as a weight.  On dense residuals — which is every
    real case, ZWDX has no NaNs — the two are identical, so already-trained runs and
    their logged curves are unaffected.
    """
    batch, raw = _batch(zwd_value=30.0, seed=8)
    out = physics_zwd_consistency(batch, preds_normalised=False,
                                  latitude_weight_enabled=True)

    diff = _offline_zwd(*raw) - 30.0
    w = np.cos(np.deg2rad(LAT))
    w = (w / w.mean())[:, None]
    old_consistency = np.mean(np.abs(diff * w))     # the previous implementation
    old_bias = np.mean(diff * w)

    np.testing.assert_allclose(float(out["consistency"]), old_consistency, rtol=1e-9)
    np.testing.assert_allclose(float(out["bias_mm"]), old_bias, rtol=1e-9)


def test_land_only_matches_offline_land_masked_mean():
    """land_only must equal the offline cos-weighted mean restricted to land."""
    land = _land_mask()
    batch, raw = _batch(zwd_value=40.0, seed=9, land=land)
    out = physics_zwd_consistency(batch, preds_normalised=False,
                                  latitude_weight_enabled=True, land_only=True)

    diff = _offline_zwd(*raw) - 40.0
    per_field = [cos_weighted_mean(diff[b, t_i], LAT, land)
                 for b in range(B) for t_i in range(T)]
    np.testing.assert_allclose(float(out["bias_mm"]), np.mean(per_field), rtol=1e-9)


def test_land_only_actually_changes_the_number():
    """Guard against the mask silently doing nothing."""
    land = _land_mask()
    batch, _ = _batch(zwd_value=40.0, seed=9, land=land)
    glob = physics_zwd_consistency(batch, preds_normalised=False, land_only=False)
    masked = physics_zwd_consistency(batch, preds_normalised=False, land_only=True)
    assert abs(float(glob["bias_mm"]) - float(masked["bias_mm"])) > 1e-6


def test_land_only_refuses_a_batch_without_an_lsm_static_var():
    """land_only + no lsm -> raise, never silently reduce over the globe.

    A fallback would log ``consistency``/``bias_mm`` as land-only means while in
    fact training the constraint over ocean, where ZWDX is extrapolation rather
    than observation.  That is a wrong experiment rather than a degraded one, and
    the logged numbers would look entirely normal while it happened -- so the
    term refuses the batch instead.
    """
    batch, _ = _batch(zwd_value=40.0, seed=9, land=None)
    with pytest.raises(ValueError, match="lsm"):
        physics_zwd_consistency(batch, preds_normalised=False, land_only=True)

    # The refusal must be specific to land_only: the same lsm-less batch is still
    # a perfectly valid global one, so this cannot be a malformed-batch failure.
    assert physics_zwd_consistency(batch, preds_normalised=False,
                                   land_only=False) is not None


def test_land_only_blocks_gradient_from_ocean_cells():
    """The whole point: ocean columns must not train q under land_only."""
    land = _land_mask()
    batch, _ = _batch(zwd_value=40.0, seed=10, requires_grad=True, land=land)
    physics_zwd_consistency(batch, preds_normalised=False,
                            land_only=True)["consistency"].backward()

    # q grad is [B, T, L, H, W]; collapse everything but the spatial dims.
    g = batch.atmos_vars["q"].grad.abs().sum(dim=(0, 1, 2)).numpy()
    assert np.all(g[~land] == 0), "ocean cells must receive no physics gradient"
    assert np.any(g[land] > 0), "land cells must still receive physics gradient"


def test_penalty_falls_back_to_mslp_without_geopotential():
    """No static z -> ps = msl (no underground masking) -> larger integrated ZWD."""
    batch, _ = _batch(zwd_value=0.0, seed=6)
    with_z = physics_zwd_consistency(batch, preds_normalised=False,
                                     latitude_weight_enabled=False)

    nogeo, _ = _batch(zwd_value=0.0, seed=6)
    nogeo.static_vars = {}
    without_z = physics_zwd_consistency(nogeo, preds_normalised=False,
                                        latitude_weight_enabled=False)

    assert float(without_z["bias_mm"]) > float(with_z["bias_mm"])
