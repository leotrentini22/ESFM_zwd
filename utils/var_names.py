# Copyright (c) 2026 ETH Zurich
# Authors: see CONTRIBUTORS.md
# Licensed under the MIT License. See the LICENSE file in the repository root.

"""Variable-name tables and the small helpers that depend on them.

Split out of :mod:`utils.dataset` so that consumers which only need to translate
between short names, source-store names and saved-prediction names -- notably
:mod:`utils.merge_predictions` and :mod:`utils.save_targets` -- do not have to import
the training data pipeline and its dependencies (torch datasets, mmnpz, cftime,
torchdata). ``utils.dataset`` re-exports everything defined here, so existing
``from utils.dataset import d_srf_abr2full`` style imports keep working.
"""

import os
from typing import Optional

import numpy as np

try:
    from esfm.normalisation import LOG_TRANSFORM_VARS, LOG_TRANSFORM_EPS
except ImportError:  # pragma: no cover - depends on the environment, not the code
    # ``esfm/__init__.py`` imports the model, and with it torch/huggingface_hub. That is
    # always available inside the training and inference containers but not in a bare
    # analysis environment, where utils.save_targets is still useful for writing targets
    # for prediction stores that already exist. esfm/normalisation.py has no intra-package
    # imports, so load it straight off disk rather than duplicating its two constants and
    # letting them drift out of sync.
    import importlib.util

    _norm_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'esfm', 'normalisation.py'
    )
    _spec = importlib.util.spec_from_file_location('_esfm_normalisation', _norm_path)
    _norm = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_norm)
    LOG_TRANSFORM_VARS = _norm.LOG_TRANSFORM_VARS
    LOG_TRANSFORM_EPS = _norm.LOG_TRANSFORM_EPS


d_srf_abr2full = {"2t": "2m_temperature", 
                  "10u": "10m_u_component_of_wind", 
                  "10v": "10m_v_component_of_wind", 
                  "msl": "mean_sea_level_pressure", 
                  "tp": "total_precipitation",
                  "tp_log": "total_precipitation_log",
                  "tp_mswep": "total_precipitation_MSWEP",
                  "tp_mswep_log": "total_precipitation_MSWEP_log",
                  "pe": "potential_evaporation",
                  "e": "evaporation",
                  "r": "runoff",
                  "swvl": "volumetric_soil_water_layer",
                  "swvl_1": "volumetric_soil_water_layer_1",
                  "swc": "soil_water_content",
                  "tws": "terrestrial_water_storage",
                  "tws_gou": "terrestrial_water_storage_Gou",
                  "tws_itsg": "terrestrial_water_storage_ITSG",
                  "slhf": "surface_latent_heat_flux",
                  "sshf": "surface_sensible_heat_flux",
                  "ssr": "surface_net_solar_radiation", 
                  "str": "surface_net_thermal_radiation",
                  "ssrd": "surface_solar_radiation_downwards",
                  "strd": "surface_thermal_radiation_downwards",
                  "tsr": "top_net_solar_radiation",
                  "ttr": "top_net_thermal_radiation",
                  "tisr": "toa_incident_solar_radiation",
                  "sst": "sea_surface_temperature",
                  "ci": "sea_ice_cover",
                  "co2": "global_CO2",
                  "pe_6hr": "potential_evaporation_6hr",
                  "e_6hr": "evaporation_6hr",
                  "r_6hr": "runoff_6hr",
                  "tp_6hr": "total_precipitation_6hr",
                  "slhf_6hr": "surface_latent_heat_flux_6hr",
                  "sshf_6hr": "surface_sensible_heat_flux_6hr",
                  "ssr_6hr": "surface_net_solar_radiation_6hr", 
                  "str_6hr": "surface_net_thermal_radiation_6hr",
                  "ssrd_6hr": "surface_solar_radiation_downwards_6hr",
                  "strd_6hr": "surface_thermal_radiation_downwards_6hr",
                  "tsr_6hr": "top_net_solar_radiation_6hr",
                  "ttr_6hr": "top_net_thermal_radiation_6hr",
                  "sf_6hr": "snowfall_6hr",
                  "ir_mod": "MOD05_L2_avg_IR", 
                  "nir_mod": "MOD05_L2_avg_NIR",
                  "ir_myd": "MYD05_L2_avg_IR",
                  "nir_myd": "MYD05_L2_avg_NIR",
                  "u_10m_cosmo": "U_10M",
                  "v_10m_cosmo": "V_10M",
                  "vmax_10m": "VMAX_10M",
                  "2d": "TD_2M",
                  "sp": "PS",
                  "clct_cosmo": "CLCT",
                  "alhfl_s": "ALHFL_S",
                  "ashfl_s": "ASHFL_S",
                  "asob_s": "ASOB_S",
                  "athb_s": "ATHB_S",
                  "tp_cosmo": "TOT_PREC",
                  "tcwv": "TQV",
                  "w_snow_cosmo": "W_SNOW",
                  "2q": "2m_specific_humidity",
                  "pa": "air_pressure",
                  "dt": "dew_point_temperature",
                  "wd": "wind_from_direction",
                  "ws": "wind_speed",
                  "ts": "time_shift_minutes",
                  "zwd": "zenith_wet_delay"
                  }
d_static_abr2full = {"lsm": "land_sea_mask", 
                     "z": "geopotential_at_surface", 
                     "slt": "soil_type",
                     "z_cosmo": "FI",
                     "hsurf": "HSURF",
                     "p0fl": "P0FL"} ## nonexisting variable in wb2: "slt": "soil_type"
d_atmos_abr2full = {"z": "geopotential", 
                    "u": "u_component_of_wind", 
                    "v": "v_component_of_wind", 
                    "t": "temperature", 
                    "q": "specific_humidity", 
                    "w": "vertical_velocity",}

d_srf_full2abr = {v: k for k, v in d_srf_abr2full.items()}
d_static_full2abr = {v: k for k, v in d_static_abr2full.items()}
d_atmos_full2abr = {v: k for k, v in d_atmos_abr2full.items()}

def _resolve_surf_var_name(k: str, data_vars) -> Optional[str]:
    """Resolve a surface short name to the variable to read from the main dataset.

    Returns ``None`` when the variable is not in the main dataset, in which case the
    caller should fall back to the extended datasets.

    Variables in ``LOG_TRANSFORM_VARS`` (currently ``tp_mswep_log``) are stored *raw*
    in the source zarrs and log-transformed at normalisation time
    (:func:`esfm.normalisation.normalise_surf_var`), so they resolve to their raw source
    name. A pre-transformed field in the store would be transformed a second time, so
    that case is rejected rather than silently accepted.
    """
    full_name = d_srf_abr2full[k]
    if k not in LOG_TRANSFORM_VARS:
        if k.endswith('_log'):
            raise ValueError(
                f"'{k}' is a log-space variable but is not registered in "
                f"LOG_TRANSFORM_VARS, so no transform would be applied while the "
                f"'{k}' entry in the stats JSON is a location/scale of the "
                f"*transformed* field. That combination silently mis-normalises the "
                f"variable. Register it in esfm/normalisation.py -- after checking its "
                f"stats match the accumulation period of the source variable -- or use "
                f"the raw name '{k[:-len('_log')]}'."
            )
        return full_name if full_name in data_vars else None

    if full_name in data_vars:
        raise ValueError(
            f"Source dataset contains '{full_name}', but '{k}' is transformed at "
            f"normalisation time (log(1 + x/{LOG_TRANSFORM_EPS:g}) in "
            f"esfm/normalisation.py). Reading an already-transformed field would apply "
            f"the transform twice. Read the raw variable instead, or remove '{k}' from "
            f"LOG_TRANSFORM_VARS."
        )
    raw_name = full_name.replace('_log', '')
    return raw_name if raw_name in data_vars else None


def output_surf_var_name(k: str) -> str:
    """Full variable name to write a *saved prediction* under.

    Identical to ``d_srf_abr2full`` except for the ``LOG_TRANSFORM_VARS``: predictions
    are saved after :meth:`Batch.unnormalise`, which inverts the log transform, so the
    values are the raw physical quantity and carrying a ``_log`` suffix into the output
    zarr would misdescribe them. ``tp_mswep_log`` is therefore written as
    ``total_precipitation_MSWEP`` -- the same name and units the MSWEP source zarr and
    the downstream evaluation use.
    """
    full_name = d_srf_abr2full.get(k, k)
    return full_name.replace('_log', '') if k in LOG_TRANSFORM_VARS else full_name


# Surface variables that cannot physically be negative. Note this is the precipitation
# family only: evaporation (`e`, `pe`) and the radiation/flux terms legitimately take
# either sign, so they must not be clipped.
NON_NEGATIVE_SURF_VARS = frozenset({
    'tp', 'tp_log', 'tp_6hr', 'tp_mswep', 'tp_mswep_log', 'tp_cosmo',
})


def clip_surf_var_prediction(arr, k: str):
    """Clip physically non-negative surface *predictions* at zero.

    Applied to predictions only, never to targets, and only on the way into the saved
    zarr -- the training loss stays in normalised space where the model is free to
    overshoot. This mirrors the 28 ``xr.where(x > 0, x, 0)`` guards the previous repo
    applied before ``to_zarr`` (SwissCliM_aurora ``inference_direct.py``).

    Belt and braces alongside the log transform, which already bounds the inverse below
    at ``-LOG_TRANSFORM_EPS`` (-0.01 mm): this snaps that residual to exactly 0 so the
    downstream ETS thresholds see a clean non-negative field. It is the *only* guard on
    the raw (non-log) precip variables, which are otherwise unbounded below.

    Uses ``np.maximum`` rather than the old repo's ``xr.where(x > 0, x, 0)``: the latter
    also silently rewrites NaN to 0, since ``NaN > 0`` is False. ``np.maximum``
    propagates NaN, so a genuine failure stays visible.
    """
    if k not in NON_NEGATIVE_SURF_VARS:
        return arr
    return np.maximum(arr, 0)
