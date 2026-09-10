"""
Differentiable, GPU-friendly ZWD (Zenith Wet Delay) integration for use as a
physics-consistency loss during training.

This is a torch port of the numpy/xarray reference implementation in
``scripts/postprocess/zwdlib/physics.py`` (functions ``estimate_surface_pressure``,
``compute_dp``, ``compute_nwet_zwd``); ``tests/test_physics_zwd_parity.py`` pins the
two implementations together. It vertically integrates predicted specific
humidity ``q`` and temperature ``t`` profiles (with surface pressure derived from
``msl`` + surface geopotential) to obtain ZWD in millimetres.

The result is compared against the model's directly predicted ``zwd`` surface head
to form a self-consistency residual (see :func:`physics_zwd_consistency`).

All operations are differentiable so gradients flow into the q/t/msl heads *and*
the zwd head (the "consistency, both sides" variant).
"""

import torch

from esfm.normalisation import unnormalise_surf_var, unnormalise_atmos_var
from utils.physics_constants import G, R_D, K1, K2, K2_PRIME, K3, T_LAPSE, EPS_W

LAND_THRESHOLD = 0.5  # land_sea_mask cut for the land-only physics restriction


def estimate_surface_pressure(mslp: torch.Tensor, z_sfc: torch.Tensor,
                              t_sfc: torch.Tensor = None) -> torch.Tensor:
    """Estimate surface pressure [Pa] from MSLP and surface geopotential.

    Barometric/hypsometric formula: Ps = MSLP * (1 - L*h/T0) ** (g/(Rd*L)),
    with h = z_sfc / g the surface elevation [m], L the standard lapse rate,
    and T0 the mean column temperature (2m temperature if available, else 288.15 K).

    Args:
        mslp:  Mean sea level pressure [Pa], shape [..., H, W].
        z_sfc: Surface geopotential [m^2/s^2], broadcastable to mslp.
        t_sfc: Optional 2m temperature [K] for a better T0.
    """
    h = z_sfc / G
    T0 = t_sfc if t_sfc is not None else 288.15
    exponent = G / (R_D * T_LAPSE)
    # clamp the base to be positive for numerical safety over very high terrain
    base = (1.0 - T_LAPSE * h / T0).clamp(min=1e-3)
    return mslp * base ** exponent


def _layer_thickness(pressure_pa: torch.Tensor, ps: torch.Tensor) -> torch.Tensor:
    """Trapezoidal pressure-layer thicknesses dp [Pa], masked below the surface.

    Vectorised torch port of ``compute_dp``. ``pressure_pa`` must be 1D and sorted
    ascending (low pressure -> high pressure). ``ps`` has shape [..., H, W]; the
    returned tensor has a level dimension inserted: [..., L, H, W].
    """
    p = pressure_pa                                   # [L]
    L = p.shape[0]

    # Base trapezoidal weights per level.
    dp = torch.empty_like(p)
    dp[0] = 0.5 * (p[1] - p[0])
    dp[-1] = 0.5 * (p[-1] - p[-2])
    dp[1:-1] = 0.5 * (p[2:] - p[:-2])

    # Upper edge (towards space) of each level's trapezoidal cell.
    upper_edge = torch.empty_like(p)
    upper_edge[0] = p[0] - 0.5 * (p[1] - p[0])
    upper_edge[1:] = 0.5 * (p[1:] + p[:-1])

    # Pressure just below each level (inf below the lowest level).
    next_p = torch.empty_like(p)
    next_p[:-1] = p[1:]
    next_p[-1] = float("inf")

    # Broadcast helpers: level dim goes at position -3 (before H, W).
    view = (1,) * (ps.dim() - 2) + (L, 1, 1)
    p_b = p.view(view)
    dp_b = dp.view(view)
    ue_b = upper_edge.view(view)
    next_b = next_p.view(view)
    ps_b = ps.unsqueeze(-3)                            # [..., 1, H, W]

    # Mask underground levels (p > ps -> 0 contribution).
    above = p_b <= ps_b
    dp_masked = torch.where(above, dp_b, torch.zeros_like(dp_b * ps_b))

    # Extend the lowest above-surface level down to the actual surface pressure.
    is_lowest = above & (next_b > ps_b)
    dp_adjusted = (ps_b - ue_b).clamp(min=0.0)
    dp_adjusted = torch.minimum(dp_adjusted, 2.0 * dp_b)
    dp_masked = torch.where(is_lowest, dp_adjusted, dp_masked)
    return dp_masked


def compute_zwd_mm(q: torch.Tensor, t: torch.Tensor, pressure_pa: torch.Tensor,
                   ps: torch.Tensor, k2: float = K2) -> torch.Tensor:
    """ZWD [mm] via direct per-level wet-refractivity integration in p-coords.

    ZWD = 1e-6 * sum_level [ N_wet * (Rd * Tv) / (g * p) * dp ], * 1000 mm/m.

    Args:
        q:  Specific humidity [kg/kg], shape [..., L, H, W].
        t:  Temperature [K], shape [..., L, H, W].
        pressure_pa: Pressure levels [Pa], 1D [L], sorted ascending.
        ps: Surface pressure [Pa], shape [..., H, W].
        k2: Refractivity constant on the ``e/T`` term [K/hPa]. Defaults to the full
            ``K2`` (Bevis et al. 1994, consistent with NGL processing), the convention
            every existing run used. Pass ``K2_PRIME`` for the reduced Davis et al.
            (1985) constant matching a ``ZTD - ZHD(total ps)`` label -- see the note
            in ``utils/physics_constants.py``.
    """
    dp = _layer_thickness(pressure_pa, ps)            # [..., L, H, W]
    view = (1,) * (q.dim() - 3) + (pressure_pa.shape[0], 1, 1)
    p_b = pressure_pa.view(view)

    # Vapour pressure [hPa].
    e_pa = (q * p_b) / (EPS_W + (1.0 - EPS_W) * q)
    e_hpa = e_pa / 100.0

    # Wet refractivity [N-units] and virtual temperature [K].
    n_wet = k2 * (e_hpa / t) + K3 * (e_hpa / t ** 2)
    t_v = t * (1.0 + 0.608 * q)

    integrand = n_wet * (R_D * t_v) / (G * p_b) * dp
    zwd_m = 1e-6 * integrand.sum(dim=-3)              # sum over level -> [..., H, W]
    return zwd_m * 1000.0


def _sorted_pressure(atmos_levels, q, t, device, dtype):
    """Build ascending pressure [Pa] and reorder q/t along the level dim to match."""
    levels_hpa = torch.as_tensor(atmos_levels, device=device, dtype=dtype)
    pressure_pa = levels_hpa * 100.0
    order = torch.argsort(pressure_pa)
    pressure_pa = pressure_pa[order]
    # level dim is -3 for q/t of shape [..., L, H, W]
    q = q.index_select(-3, order)
    t = t.index_select(-3, order)
    return pressure_pa, q, t


def physics_zwd_consistency(pred_batch, *, preds_normalised: bool,
                            latitude_weight_enabled: bool = True,
                            detach_zwd_pred: bool = False,
                            land_only: bool = False,
                            offset_mm: float = 0.0,
                            reduced_k2: bool = False):
    """Latitude-weighted ZWD self-consistency between integrated and predicted ZWD.

    Integrates the predicted q/t/msl into a ZWD field and compares it to the
    directly predicted ``zwd`` head.

    With ``land_only=True`` the residual is restricted to GNSS-trustworthy cells
    (``lsm > 0.5``), because the ZWDX label over ocean is unconstrained
    extrapolation rather than observation; a batch without ``lsm`` is refused
    outright rather than reduced globally (see Raises). The restriction is
    applied by zeroing the *weights*, not by masking ``diff`` with NaNs: the
    reduction below is a proper weighted mean, so ``sum(f*w)/sum(w)`` stays
    comparable with the offline ``zwdlib.stats.cos_weighted_mean`` used by the
    Step-1/2 analyses. Masking via NaN + ``nanmean`` would not, because a land
    mask is latitude-dependent and the cos(lat) normalisation is computed over
    all latitudes.

    With ``detach_zwd_pred=False`` (default) both sides are differentiable: the
    constraint pulls the q/t/msl fields *and* the zwd head towards consistency.
    This lets the optimiser lower the residual by moving the (directly supervised)
    zwd head towards a possibly-biased integral -- a shortcut that can corrupt zwd.

    With ``detach_zwd_pred=True`` the predicted zwd is treated as a fixed teacher
    (no gradient): the residual then only shapes q/t/msl to integrate to the
    already-supervised zwd, isolating the debiasing signal onto the humidity
    profile. Use this variant when you trust the zwd label as ground truth.

    This same function is also used as a *truth-integration diagnostic* by passing
    a ground-truth batch: integrating true q/t/msl and comparing to the true zwd
    label reveals the irreducible offset of the integration scheme itself. A
    non-zero ``bias_mm`` there means forcing model consistency to 0 teaches q to
    compensate for a label/scheme mismatch rather than debiasing a real error.

    Returns a dict (or ``None`` if the batch lacks the required variables) with:

    * ``consistency``: mean-absolute residual in ZWD-normalised units (divided by
      the ``zwd`` normalisation scale) so its magnitude is comparable to the other
      normalised loss terms. This is the term added to the training loss.
    * ``bias_mm``: signed mean of (integrated - predicted) in millimetres, always
      computed from the *unshifted* residual regardless of ``offset_mm``. Since
      the ``zwd`` head is anchored by direct supervision to the true ZWD, a
      non-zero bias here is largely the signature of a biased humidity profile;
      watching it move towards 0 is the q-debiasing signal. With ``offset_mm``
      set it should settle near ``offset_mm`` instead, and its *stability* (sd
      against the ~0.73 mm batch-noise floor given by the truth diagnostic) is
      the primary readout of whether the constraint has stopped fighting the MAE
      loss over a constant.

    ``offset_mm`` retargets the constraint to ``(integrated - predicted) ==
    offset_mm`` rather than ``== 0``. Pass the Step-1 reference offset
    ``r = I(q_ERA5) - ZWDX`` (+3.66 mm on land) so the loss teaches the structure
    of the GNSS correction instead of forcing its mean level into the humidity
    profile; see the extended note at the residual below. Default 0.0 reproduces
    the original behaviour exactly.

    Both are reduced over the same weights, so with ``land_only=True`` they are
    land-only means and should be read against the land columns of the offline
    analyses, not the global ones.

    ``reduced_k2=True`` switches the ``e/T`` refractivity constant from the full
    ``K2`` to the reduced ``K2_PRIME = K2 - (Mw/Md)*K1``, which is the constant that
    belongs in ``N_wet`` when the label is an operational GNSS ZWD (``ZTD`` minus a
    ``ZHD`` computed from *total* surface pressure). It lowers the integral by ~3.3 %
    globally, i.e. several mm, and therefore moves ``bias_mm`` and any ``offset_mm``
    calibrated against it. Default ``False`` keeps every existing run reproducible.
    Do not combine a non-zero ``offset_mm`` with ``reduced_k2=True`` without
    re-measuring ``r``: the published +3.66 mm land offset was measured under full
    ``K2`` and is not the right constant under ``K2_PRIME``.

    That +3.66 mm is also stale in a second, smaller way as of 2026-09-01: it was
    measured with the Rueger (2002) coefficients, and the switch to Bevis (1994)
    lowers the integral by a further ~0.46 % (~0.5 mm). Re-measure with
    ``scripts/postprocess/reference_offset.py`` before relying on it.

    Raises:
        ValueError: if ``land_only=True`` but the batch carries no ``lsm`` static
            variable. This is deliberately fatal rather than a silent fall back to
            a global reduction, because that fallback would keep training the
            constraint over ocean while labelling the logged
            ``consistency``/``bias_mm`` as land-only means -- the run would look
            entirely healthy while measuring the wrong thing. Fix by adding
            ``lsm`` to ``static_vars`` in the dataset config, or by passing
            ``--no-physics_land_only``. Pinned by
            ``tests/test_physics_zwd_loss.py``
            ``::test_land_only_refuses_a_batch_without_an_lsm_static_var``.
    """
    surf = pred_batch.surf_vars
    atmos = pred_batch.atmos_vars
    if "zwd" not in surf or "q" not in atmos or "t" not in atmos or "msl" not in surf:
        return None

    meta = pred_batch.metadata
    locations, scales = meta.locations, meta.scales
    atmos_levels = meta.atmos_levels

    # --- Bring predictions to physical units ---
    if preds_normalised:
        q = unnormalise_atmos_var(atmos["q"], "q", locations, scales, atmos_levels)
        t = unnormalise_atmos_var(atmos["t"], "t", locations, scales, atmos_levels)
        msl = unnormalise_surf_var(surf["msl"], "msl", locations, scales)
        zwd_pred = unnormalise_surf_var(surf["zwd"], "zwd", locations, scales)
        t2m = (unnormalise_surf_var(surf["2t"], "2t", locations, scales)
               if "2t" in surf else None)
        z_key = "z"
        z_sfc = pred_batch.static_vars.get(z_key)
        if z_sfc is not None:
            z_sfc = unnormalise_surf_var(z_sfc, z_key, locations, scales)
        lsm = pred_batch.static_vars.get("lsm")
        if lsm is not None:
            # lsm is stored with loc 0 / scale 1, so this is a no-op today; keep it
            # symmetric with z so a stats change cannot silently shift the threshold.
            lsm = unnormalise_surf_var(lsm, "lsm", locations, scales)
    else:
        q, t = atmos["q"], atmos["t"]
        msl, zwd_pred = surf["msl"], surf["zwd"]
        t2m = surf.get("2t")
        z_sfc = pred_batch.static_vars.get("z")
        lsm = pred_batch.static_vars.get("lsm")

    # Static fields are constant inputs; no gradient needed.
    if z_sfc is not None:
        z_sfc = z_sfc.detach()
    if lsm is not None:
        lsm = lsm.detach()

    device, dtype = zwd_pred.device, zwd_pred.dtype
    pressure_pa, q, t = _sorted_pressure(atmos_levels, q, t, device, dtype)

    # Surface pressure: use surface geopotential when available (correct over
    # mountains), otherwise fall back to MSLP.
    if z_sfc is not None:
        ps = estimate_surface_pressure(msl, z_sfc, t_sfc=t2m)
    else:
        ps = msl

    k2 = K2_PRIME if reduced_k2 else K2
    zwd_int = compute_zwd_mm(q, t, pressure_pa, ps, k2=k2)   # [B, T, H, W], mm

    # Optionally freeze the predicted zwd head so the residual only trains q/t/msl.
    if detach_zwd_pred:
        zwd_pred = zwd_pred.detach()

    # Signed residual in mm. ``offset_mm`` shifts the *target* of the constraint from
    # (zwd_int - zwd_pred) == 0 to == offset_mm.
    #
    # Why that is not a fudge factor: the zwd head is supervised towards the ZWDX label
    # Z, while q is supervised by the main MAE loss towards ERA5. Step 1 measured
    # r = I(q_ERA5) - Z = +3.66 mm on land, so at the point where the MAE loss is
    # satisfied this residual sits at +3.66 mm, not 0. Demanding 0 therefore asks q to
    # give up that entire constant against the MAE loss, on every land cell, forever --
    # and with detach_zwd_pred=True the head is pinned, so q concedes it alone. That
    # standoff is the source of the undamped zwd_bias_mm oscillation (sd 4.23 mm against
    # a 0.73 mm batch-noise floor). Setting offset_mm=r removes the constant from the
    # fight and leaves the constraint acting only on *departures* from it, i.e. on the
    # spatial/temporal structure of the GNSS correction, which is where the per-cell
    # observational information actually is.
    #
    # Note this is deliberately a fixed scalar, not a per-cell map and not estimated
    # per batch: subtracting the full per-cell r would reduce the constraint to
    # I(q_model) == I(q_ERA5), i.e. reproducing ERA5's own integral, which discards the
    # GNSS correction entirely (the dropped "Run 4"). A per-batch estimate would make
    # the fixed point drift with the data. See docs/zwd_next_steps.md.
    #
    # Only the *loss* sees the shift. ``bias_mm`` below is always reported from the
    # unshifted residual, so it keeps meaning the same thing it meant in every previous
    # run and stays comparable with the Step-1/2c offline numbers -- which matters
    # because the stability criterion for these runs is the standard deviation of
    # zwd_bias_mm against the 0.73 mm batch-noise floor. Under a non-zero offset a
    # healthy run should settle zwd_bias_mm near +offset_mm rather than near 0.
    diff_raw = zwd_int - zwd_pred                            # [B, T, H, W], mm (signed)
    diff = diff_raw - offset_mm if offset_mm != 0.0 else diff_raw

    # Build the reduction weights: cos(lat) latitude weighting and/or a land mask.
    weight = None
    if latitude_weight_enabled:
        w = torch.cos(torch.deg2rad(meta.lat))
        weight = (w / w.mean())[..., None]                   # [H, 1], broadcasts over W
    if land_only:
        if lsm is None:
            # Falling back to a global mean here would silently mislabel the logged
            # consistency/bias as land-only and quietly train the constraint over
            # ocean, where ZWDX is extrapolation rather than observation. That is a
            # wrong experiment rather than a degraded one, so refuse it.
            raise ValueError(
                "land_only=True but the batch has no 'lsm' static variable, so the "
                "land restriction cannot be applied. Add 'lsm' to static_vars in the "
                "dataset config, or set --no-physics_land_only."
            )
        land = (lsm > LAND_THRESHOLD).to(diff.dtype)
        weight = land if weight is None else weight * land

    # Weighted mean sum(f*w)/sum(w), with non-finite residuals carrying zero weight.
    # This is the same estimator as zwdlib.stats.cos_weighted_mean, so the logged
    # numbers stay directly comparable with the offline analyses. It is identical to
    # the previous `(diff * w).nanmean()` whenever diff is dense (which it is: ZWDX
    # has no NaNs and predictions are dense), but unlike nanmean it stays correct
    # once the weights are latitude-dependent, as a land mask makes them.
    finite = torch.isfinite(diff)
    safe = torch.where(finite, diff, torch.zeros_like(diff))
    if weight is None:
        w_full = finite.to(diff.dtype)
    else:
        w_full = weight * finite.to(diff.dtype)
    denom = w_full.sum().clamp(min=torch.finfo(diff.dtype).tiny)
    consistency_mm = (safe.abs() * w_full).sum() / denom
    # bias_mm deliberately uses the *unshifted* residual (see the offset_mm note above),
    # so it remains the same diagnostic across runs with and without an offset. The two
    # coincide when offset_mm == 0, which is every pre-existing run.
    safe_raw = torch.where(finite, diff_raw, torch.zeros_like(diff_raw))
    bias_mm = (safe_raw * w_full).sum() / denom

    # Loss term is in normalised units for comparability with the other terms;
    # bias is reported in physical mm as an interpretable q-debiasing diagnostic.
    zwd_scale = scales.get("zwd", 1.0)
    return {"consistency": consistency_mm / zwd_scale, "bias_mm": bias_mm}
