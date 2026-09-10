"""Physical constants shared by the two ZWD integrator implementations.

The wet-delay integration exists twice on purpose — ``utils/physics_zwd.py`` is the
differentiable torch version that runs inside the training loss, and
``scripts/postprocess/zwdlib/physics.py`` is the numpy/xarray reference used by the
offline analyses. The two run in *different* environments (the analysis scripts use
a conda env without torch), so the implementations stay separate and are pinned to
each other by ``tests/test_physics_zwd_parity.py``.

The constants, however, must be identical by construction rather than by test, so
they live here. This module deliberately imports nothing: it has to be cheap and
safe to import from both environments.

Values follow Bevis et al. (1994), consistent with NGL processing. The ZWDX labels
these models train and are scored against are produced by NGL, whose documented
processing (geodesy.unr.edu/gps/ngl.acn.txt) uses the Bevis coefficients, so the
integrator has to use them too or it is comparing against a different definition of
ZWD than the one in the data. Superseded Rueger (2002) "best average" on 2026-09-01;
that swap lowers the integrated ZWD by ~0.46 % (~0.5 mm on a ~118 mm global mean).

NGL quotes the refractivity constants in SI (K/Pa and K^2/Pa); this module works in
K/hPa throughout, matching the ``e_hpa`` used in both integrators, so each value is
the NGL number times 100.
"""

G       = 9.80665     # standard gravity [m/s^2]
R_D     = 287.05      # gas constant, dry air [J/(kg*K)]
K1      = 77.6        # refractivity constant, dry term [K/hPa]        (0.776   K/Pa)
K2      = 70.4        # refractivity constant, wet 1/T term [K/hPa]    (0.704   K/Pa)
K3      = 373900.0    # refractivity constant, wet 1/T^2 term [K^2/hPa] (3739.0 K^2/Pa)
T_LAPSE = 0.0065      # standard temperature lapse rate [K/m]

# Ratio of molar masses Mw/Md = 18.0152 / 28.9644 = 0.621977..., the value NGL uses to
# form k2'. Kept at the 0.622 rounding it has always had: it agrees with the exact
# ratio to 4 significant figures, and it is also the constant in the vapour-pressure
# conversion e = q*p / (EPS_W + (1-EPS_W)*q) in both integrators, so sharpening it
# here would perturb e as well for no physical gain (~4e-5 relative).
EPS_W = 0.622

# --- Which k2 belongs in N_wet: the full one or the reduced one? -------------------
#
# Total refractivity splits as
#
#     N = k1 * Pd/T  +  k2 * e/T  +  k3 * e/T^2                                   (1)
#
# with Pd = P - e the *dry-air partial* pressure. GNSS processing never works with
# Pd: the hydrostatic delay it removes is Saastamoinen/Davis ZHD, which is a function
# of *total* surface pressure. Rewriting (1) in terms of total pressure P (Davis et
# al. 1985) moves part of the dry term into the wet one:
#
#     N = k1 * P/T  +  k2' * e/T  +  k3 * e/T^2,      k2' = k2 - (Mw/Md) * k1      (2)
#
# so the delay splits into ZHD = 1e-6 * k1 * Rd * integral(rho dz)  (= Saastamoinen
# from total surface pressure) and
#
#     ZWD = 1e-6 * integral( k2' * e/T + k3 * e/T^2 ) dz.                          (3)
#
# An operational GNSS ZWD is ZTD - ZHD(total surface pressure), so it is the (3)
# quantity and the matching integrator constant is K2_PRIME, not K2. Integrating
# full K2 against such a label overstates ZWD by roughly (K2 - K2_PRIME) / (K2 +
# K3/Tm) ~ 3.3 % (see docs/zwd_next_steps.md), which is humidity-scaled and therefore
# largest in the tropics.
#
# NGL forms exactly this k2' from the Bevis coefficients for its own ZWD->IWV step, so
# deriving it here (rather than hardcoding a second literal) keeps it in lockstep with
# K1/K2 above: change a coefficient and k2' follows, with no silent mismatch.
#
# The physics loss (utils/physics_zwd.py::physics_zwd_consistency) always integrates
# with K2_PRIME. K2 is kept as a plain constant because K2_PRIME is derived from it,
# and because the offline integrator (scripts/postprocess/zwdlib/physics.py) still
# takes ``k2`` as an argument to reproduce and compare against historical full-K2 runs.
K2_PRIME = K2 - EPS_W * K1        # ~= 22.13 K/hPa, the Davis et al. (1985) reduced k2
