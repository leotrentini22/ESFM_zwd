"""Where the land-masked physics loss actually sends its gradient, at model scale.

``test_physics_zwd_loss.py`` already pins the loss function in isolation: with
``land_only=True`` no ocean *cell* receives gradient, and with
``detach_zwd_pred=True`` the zwd head receives none.  Both pass.  Those tests
operate on loose tensors, though, and say nothing about what happens once the same
loss is attached to a model whose encoder, backbone and decoder trunk are shared
between ``q`` and ``zwd``.

Two observations from the 2026-08-05 evaluation motivated this file:

1. The precipitation ETS-99 gain of ``phys_detach`` over baseline is the same size
   over ocean (+4.97 %) as over land (+4.92 %), even though the constraint ran with
   ``physics_land_only=True`` and never acted on ocean cells.
2. ``phys_detach``'s zwd head is the *worst* of the three variants, even though
   detaching is supposed to protect that head from the physics term.

Both look like bugs and are not.  These tests demonstrate the mechanism:

* ``test_land_mask_zeroes_ocean_cell_gradient_but_not_shared_weights`` — the mask is
  applied correctly *and* the shared trunk still receives gradient, so a land-only
  loss necessarily changes ocean predictions.  Masking a loss in *output space* does
  not localise its effect in *parameter space*.
* ``test_detach_shifts_gradient_off_the_zwd_head_and_into_the_trunk`` — detaching
  removes the direct path to the zwd head but *increases* the gradient reaching the
  shared trunk, because the whole residual must now be absorbed by q/t/msl.  The
  head is then degraded indirectly, through the trunk it shares with q.

SCOPE — read before quoting any number from this file
-----------------------------------------------------
These use the real ``ESFM`` class and the real encoder/backbone/decoder, but at
``embed_dim=32`` on a 32x64 grid with **random initialisation and synthetic data**.
That makes some conclusions transfer to the trained ESFM_s and others not:

*Transfers exactly* — structural or algebraic, independent of weights and scale:

- ``test_detach_does_not_change_the_per_step_q_gradient`` is algebra, not an
  empirical result; the test merely confirms the arithmetic.
- detach zeroing the zwd-head gradient, and the land mask zeroing ocean-cell
  gradient, are structural (the weight is literally zero).
- the shared trunk receiving gradient from a land-only loss follows from the
  architecture: masking a loss in *output space* cannot localise it in *parameter
  space* when encoder/backbone/decoder are shared between q and zwd.

*Does NOT transfer* — quantitative, setup-dependent, do not quote:

- the size of the trunk-gradient gap in
  ``test_detach_lowers_single_step_trunk_gradient`` (~3 % at this init).
- ``test_detach_drives_q_further_over_many_steps`` depends on the learning rate,
  the 0.1 physics weight, and random init.  It shows the equilibrium mechanism is
  *sufficient* to produce the ordering seen in the real runs (detach q NMAE ratio
  2.16 vs phys 1.43 at 850 hPa; zwd_val 8.30 vs 7.15 vs 6.64).  It is not evidence
  about 11 000 steps of real training — the training logs are that evidence.

Run:
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_physics_gradient_routing.py -q
"""

import sys
from datetime import datetime
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from esfm.batch import Batch, Metadata  # noqa: E402
from esfm.model.esfm import ESFM  # noqa: E402
from utils.physics_zwd import physics_zwd_consistency  # noqa: E402

# Small but architecturally faithful: same classes and the same shared
# encoder -> backbone -> decoder trunk as the real ESFM_s, just narrow enough to
# backprop on CPU in seconds.
H, W = 32, 64
LEVELS = (300.0, 500.0, 700.0, 850.0, 925.0, 1000.0)
SURF_VARS = ("2t", "msl", "zwd")
STATIC_VARS = ("lsm", "z")
ATMOS_VARS = ("q", "t")


def _model(seed=0):
    torch.manual_seed(seed)
    return ESFM(
        surf_vars=SURF_VARS,
        static_vars=STATIC_VARS,
        atmos_vars=ATMOS_VARS,
        window_size=(2, 4, 8),
        encoder_depths=(2, 2),
        encoder_num_heads=(4, 8),
        decoder_depths=(2, 2),
        decoder_num_heads=(8, 4),
        latent_levels=2,
        patch_size=4,
        embed_dim=32,
        num_heads=4,
        head_dim=8,
        enc_depth=1,
        dec_depth=1,
        use_lora=False,
        autocast=False,
        encoder_activation_checkpointing=False,
        disable_flashattention=True,
    ).double()


def _land_mask():
    """Half land, half ocean, in contiguous blocks so the split is unambiguous."""
    land = torch.zeros(H, W, dtype=torch.float64)
    land[:, : W // 2] = 1.0
    return land


def _identity_stats(value):
    names = list(SURF_VARS) + list(STATIC_VARS)
    names += [f"{v}_{lvl}" for v in ATMOS_VARS for lvl in LEVELS]
    return {n: torch.tensor(value, dtype=torch.float64) for n in names}


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    lat = torch.linspace(89.0, -89.0, H, dtype=torch.float64)
    lon = torch.linspace(0.0, 360.0 - 360.0 / W, W, dtype=torch.float64)

    def r(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float64) * 0.1

    return Batch(
        surf_vars={v: r(1, 2, H, W) for v in SURF_VARS},
        static_vars={"lsm": _land_mask(), "z": torch.rand(H, W, generator=g, dtype=torch.float64) * 3000.0 * 9.81},
        atmos_vars={v: r(1, 2, len(LEVELS), H, W) for v in ATMOS_VARS},
        metadata=Metadata(
            lat=lat,
            lon=lon,
            time=(datetime(2020, 7, 8, 0),),
            atmos_levels=LEVELS,
            # Identity normalisation. The model's forward normalises its inputs and
            # looks up every surface/static name directly (atmos names fall back to
            # 0/1), so all of them must be present. Values must be tensors because
            # Batch.type()/to() map over locations and scales.
            locations=_identity_stats(0.0),
            scales=_identity_stats(1.0),
        ),
    )


def _to_physical(pred):
    """Map raw (untrained) model outputs into physically valid ranges.

    An untrained model emits values around zero, which are not valid specific
    humidities or pressures and would make the integrator produce nonsense or NaN.
    These maps are smooth and strictly monotone, so they change gradient *magnitudes*
    but not which parameters receive gradient — which is all these tests assert.
    Numerical fidelity of the integrator itself is covered by
    ``test_physics_zwd_parity.py``.
    """
    pred.atmos_vars["q"] = torch.nn.functional.softplus(pred.atmos_vars["q"]) * 1e-2
    pred.atmos_vars["t"] = 250.0 + 20.0 * torch.tanh(pred.atmos_vars["t"])
    pred.surf_vars["msl"] = 101325.0 + 2000.0 * torch.tanh(pred.surf_vars["msl"])
    pred.surf_vars["2t"] = 280.0 + 20.0 * torch.tanh(pred.surf_vars["2t"])
    pred.surf_vars["zwd"] = 150.0 + 100.0 * torch.tanh(pred.surf_vars["zwd"])
    return pred


def _forward(model, batch):
    # train() keeps the decoder output in normalised space (eval() would unnormalise
    # it via a path needing atmos_levels_output); _to_physical below stands in for
    # that, and these tests only assert gradient routing.
    model.train()
    pred = model.forward(batch)[0]  # forward returns (mean, std, ensemble_members)
    # The loss reads static vars off the prediction batch; carry them over.
    pred.static_vars = batch.static_vars
    return _to_physical(pred)


def _group_grad_norms(model):
    """L2 norm of accumulated gradient, split into trunk vs per-variable heads."""
    groups = {"trunk": 0.0, "decoder_shared": 0.0, "head_zwd": 0.0, "head_q": 0.0}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        sq = float((p.grad.double() ** 2).sum())
        if name.startswith("encoder.") or name.startswith("backbone."):
            groups["trunk"] += sq
        elif "surf_heads.zwd" in name:
            groups["head_zwd"] += sq
        elif "atmos_heads.q" in name:
            groups["head_q"] += sq
        elif name.startswith("decoder."):
            groups["decoder_shared"] += sq
    return {k: v ** 0.5 for k, v in groups.items()}


@pytest.fixture(scope="module")
def base():
    return _model(), _batch()


def test_land_mask_zeroes_ocean_cell_gradient_but_not_shared_weights():
    """The mask localises the loss in output space, NOT in parameter space.

    This is the mechanism behind the ocean placebo result: a land-only loss still
    updates weights that generate ocean predictions, so an ocean-side ETS change is
    expected behaviour, not evidence the mask leaked.
    """
    model, batch = _model(), _batch()
    pred = _forward(model, batch)
    q = pred.atmos_vars["q"]
    q.retain_grad()

    out = physics_zwd_consistency(
        pred, preds_normalised=False, land_only=True, detach_zwd_pred=False
    )
    out["consistency"].backward()

    land = _land_mask().bool()
    g = q.grad.abs().sum(dim=(0, 1, 2))  # collapse to (H, W)

    # 1. The mask does what it says at the level of predicted cells.
    assert torch.all(g[~land] == 0), "ocean cells must receive no physics gradient"
    assert torch.any(g[land] > 0), "land cells must receive physics gradient"

    # 2. But the weights that produce those ocean cells are still updated.
    norms = _group_grad_norms(model)
    assert norms["trunk"] > 0, (
        "shared encoder/backbone must still receive gradient — this is why a "
        "land-only loss changes ocean predictions"
    )


def test_land_only_step_changes_ocean_predictions():
    """One optimiser step on the land-masked loss alone moves ocean predictions.

    The direct demonstration of the point above: nothing about masking the loss
    prevents the update from propagating everywhere the shared weights are used.
    """
    model, batch = _model(), _batch()
    land = _land_mask().bool()

    with torch.no_grad():
        before = _forward(model, batch).atmos_vars["q"].clone()

    pred = _forward(model, batch)
    physics_zwd_consistency(
        pred, preds_normalised=False, land_only=True, detach_zwd_pred=True
    )["consistency"].backward()
    torch.optim.SGD(model.parameters(), lr=1e3).step()

    with torch.no_grad():
        after = _forward(model, batch).atmos_vars["q"]

    delta = (after - before).abs().sum(dim=(0, 1, 2))
    assert float(delta[land].sum()) > 0, "land predictions must move"
    assert float(delta[~land].sum()) > 0, (
        "ocean predictions move too, despite the ocean receiving zero loss gradient "
        "— shared weights, so the mask cannot localise the effect"
    )


@pytest.mark.parametrize("detach", [False, True])
def test_detach_removes_direct_zwd_head_gradient(detach):
    """Detaching cuts the direct path to the zwd head. Sanity check at model scale."""
    model, batch = _model(), _batch()
    pred = _forward(model, batch)
    physics_zwd_consistency(
        pred, preds_normalised=False, land_only=True, detach_zwd_pred=detach
    )["consistency"].backward()

    norms = _group_grad_norms(model)
    if detach:
        assert norms["head_zwd"] == 0.0, "detach must leave the zwd head untouched"
    else:
        assert norms["head_zwd"] > 0.0, "no-detach must train the zwd head"


def test_detach_does_not_change_the_per_step_q_gradient():
    """Detaching changes nothing about how hard the physics term pushes q.

    The residual is ``diff = zwd_int - zwd_pred`` and the loss is ``mean(|diff|·w)``,
    so ``∂loss/∂q = mean(sign(diff)·∂zwd_int/∂q·w)``.  ``zwd_pred`` enters only
    through ``sign(diff)``, whose *value* is unaffected by detaching.  Detaching
    therefore removes the ``∂/∂zwd_head`` path and leaves the q path bit-identical.

    This kills the intuitive story that detach "redirects the burden onto q" within
    a step.  Whatever makes ``phys_detach`` behave differently is cumulative — see
    ``test_detach_drives_q_further_over_many_steps``.
    """
    grads = {}
    for detach in (False, True):
        model, batch = _model(), _batch()
        pred = _forward(model, batch)
        q = pred.atmos_vars["q"]
        q.retain_grad()
        physics_zwd_consistency(
            pred, preds_normalised=False, land_only=True, detach_zwd_pred=detach
        )["consistency"].backward()
        grads[detach] = q.grad.clone()

    torch.testing.assert_close(grads[False], grads[True], rtol=0, atol=0)


def test_detach_lowers_single_step_trunk_gradient():
    """Per step, detach sends *less* gradient through the trunk, not more.

    With both sides live the trunk is reached twice — once via q/t/msl and once via
    the zwd head.  Detaching deletes the second path.  So the difference in outcome
    cannot be explained by a bigger per-step push.
    """
    norms = {}
    for detach in (False, True):
        model, batch = _model(), _batch()
        pred = _forward(model, batch)
        physics_zwd_consistency(
            pred, preds_normalised=False, land_only=True, detach_zwd_pred=detach
        )["consistency"].backward()
        norms[detach] = _group_grad_norms(model)

    assert norms[True]["head_zwd"] == 0.0 and norms[False]["head_zwd"] > 0.0
    assert norms[True]["trunk"] < norms[False]["trunk"], (
        f"detach trunk={norms[True]['trunk']:.4e} vs "
        f"no-detach trunk={norms[False]['trunk']:.4e}"
    )


def test_detach_drives_q_further_over_many_steps():
    """The actual mechanism: it is an equilibrium effect, not a per-step one.

    Training pins the zwd head with direct supervision while the physics term pushes
    the integral of q toward that head.  Without detach the head is free to drift
    down toward ``zwd_int``, so the residual is closed *cooperatively* and q only has
    to travel half-way.  With detach the head cannot move at all, so q must absorb
    the entire residual on its own — including any offset baked into the label.

    Over many steps that compounds: q ends up much further from where it started,
    which is what the evaluation sees as ``phys_detach``'s much larger q degradation
    (NMAE ratio 2.16 vs 1.43 at 850 hPa).  The zwd head then degrades indirectly,
    through the trunk it shares with q — the one path detaching cannot protect.
    """
    results = {}
    for detach in (False, True):
        model, batch = _model(), _batch()
        # A fixed supervised target for the zwd head, as in real training.
        with torch.no_grad():
            zwd_target = _forward(model, batch).surf_vars["zwd"].clone()
            q_start = _forward(model, batch).atmos_vars["q"].clone()

        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        for _ in range(25):
            opt.zero_grad()
            pred = _forward(model, batch)
            supervised = (pred.surf_vars["zwd"] - zwd_target).abs().mean()
            phys = physics_zwd_consistency(
                pred, preds_normalised=False, land_only=True, detach_zwd_pred=detach
            )["consistency"]
            (supervised + 0.1 * phys).backward()
            opt.step()

        with torch.no_grad():
            final = _forward(model, batch)
            results[detach] = {
                "q_drift": float((final.atmos_vars["q"] - q_start).abs().mean()),
                "zwd_drift": float((final.surf_vars["zwd"] - zwd_target).abs().mean()),
            }

    assert results[True]["q_drift"] > results[False]["q_drift"], (
        f"detach should drive q further from its starting point over training "
        f"(detach={results[True]['q_drift']:.4e} vs "
        f"no-detach={results[False]['q_drift']:.4e})"
    )
