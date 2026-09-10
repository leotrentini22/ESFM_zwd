"""Step 2c of the ZWD physics-loss plan (see docs/zwd_next_steps.md, Step 2).

For the trained ZWD models (a no-physics baseline plus any physics variants), all
evaluated on the same 2020 test window at the same checkpoint step
(see scripts/inference/inference_ESFM_s_nm_zwd*.sh), compute:

  - directly-predicted zwd vs ZWDX, and q-integrated I(q_model) vs ZWDX
    (bias/RMSE, split land vs ocean);
  - Delta_q = q_phys - q_nophys (and detach - nophys) per level, esp. 850/925/1000 hPa;
  - spatial correlation of Delta_zwd_int with r = I(q_ERA5) - ZWDX (the Step-1 reference
    offset, recomputed here on the same 2020 window for an apples-to-apples comparison).
    r > 0 means the integral is wetter than ZWDX, so a *correcting* model has
    Delta_zwd_int < 0 there -- the wanted sign of the correlation is NEGATIVE:
      negative & land-dominated  -> model learned the real GNSS correction
      lit up over ocean/banding  -> model chased ZWDX artifacts
    Read corr_land together with corr_land_ex_antarctica (see --antarctica-lat): south
    of ~60S, ZWDX sits ~12 mm above any physical integral in the mean and up to ~50 mm
    in the high-plateau tail, so those tail cells are a high-leverage cluster that can
    carry corr_land on their own.

Three figures come out of it:
  compare_models.png                   Delta_zwd_int maps + Delta-vs-r scatters
                                       (the *correction* each run applied);
  compare_models_bias_vs_zwdx.png      the bias being corrected -- r and every model's
                                       I(q) - ZWDX, all on one colour scale;
  compare_models_bias_vs_zwdx_land.png the same panels masked to land, where the
                                       land-masked runs are the only ones that move.
The two bias figures share a colour scale so they can be read against each other; the
correction figure has its own (`--map-vmax`) because Delta is far smaller than r.

Uses the same 13-level wet-refractivity integrator as the training loss
(zwdlib/physics.py, the numpy twin of utils/physics_zwd.py).

Run with:  ./launch.sh compare_models.py [--limit-times N]
"""

import argparse
import json
import os

import cartopy.crs as ccrs
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

from zwdlib import io as zio
from zwdlib.physics import ascending_levels, integrate_zwd
from zwdlib.plots import map_panel, subsample_scatter, symmetric_vmax
from zwdlib.stats import cos_weighted_mean, region_stats, spatial_corr

# The default set is the *live* question: the masked column of the detach x land_mask
# 2x2, on the 4-epoch round. Those three runs stopped at step 11000 (8 h wall clock),
# and inference takes the highest checkpoint at a multiple of 5000 -> `step10000`.
# The unmasked arms (phys, phys_detach) were design-selection only and are archived at
# step 5000 under ESFM_outputs/ESFM_s_nm_zwd*_13ep/; reach them with `--model NAME PATH`,
# e.g.
#   --model phys /iopsstor/.../ESFM_s_nm_zwd_phys_13ep/predictions_test_set_subset_step5000.zarr
# but do not mix checkpoint steps inside one figure -- the comparison is only fair at
# matched budget, so pin the baseline to the same step as the arms you plot.
DEFAULT_MODELS = {
    "nophys": "/iopsstor/scratch/cscs/ltrentini/ESFM_outputs/ESFM_s_nm_zwd/predictions_test_set_subset_step10000.zarr",
    "phys_land": "/iopsstor/scratch/cscs/ltrentini/ESFM_outputs/ESFM_s_nm_zwd_phys_land/predictions_test_set_subset_step10000.zarr",
    "phys_land_detach": "/iopsstor/scratch/cscs/ltrentini/ESFM_outputs/ESFM_s_nm_zwd_phys_land_detach/predictions_test_set_subset_step10000.zarr",
}
BASELINE_KEY = "nophys"
FLAGGED_LEVELS_HPA = [850, 925, 1000]


def main():
    p = argparse.ArgumentParser(description="Step 2c: compare model ZWD/q outputs against ZWDX + reference offset r")
    p.add_argument("--wb2", default=zio.WB2_DEFAULT)
    p.add_argument("--zwdx", default=zio.ZWDX_DEFAULT)
    p.add_argument("--model", action="append", nargs=2, metavar=("NAME", "PATH"),
                   help="Override/add a model as NAME PATH. Repeatable. Defaults to the 3 ESFM_s_nm_zwd* runs.")
    p.add_argument("--no-defaults", action="store_true",
                   help="Start from an EMPTY model set, so only --model entries are used. "
                        "Needed whenever the arms of interest come from a different training "
                        "round than DEFAULT_MODELS: those defaults are the zwd-only runs "
                        "(ESFM_s_nm_zwd*), while e.g. the precip arms (ESFM_s_nm_zwd_precip*) "
                        "are a separate round. Without this flag the two rounds land in one "
                        "figure, which is the mistake the *_13ep note above warns about -- "
                        "different runs, not just different steps. A baseline named "
                        f"'{BASELINE_KEY}' must still be supplied via --model.")
    p.add_argument("--limit-times", type=int, default=None,
                   help="Smoke-test: only process the first N timestamps. Seasonally biased "
                        "(they are consecutive) — prefer --every-n for a quick but fair subsample.")
    p.add_argument("--every-n", type=int, default=1,
                   help="Use every N-th shared timestamp, spread across the whole window.")
    p.add_argument("--map-vmax", type=float, default=None,
                   help="Fix every Delta_zwd_int map to +/-VMAX mm instead of the per-panel robust "
                        "autoscale, so the panels are directly comparable (values outside are "
                        "clipped).")
    p.add_argument("--bias-vmax", type=float, default=None,
                   help="Colour limit for the bias-vs-ZWDX figure (+/-VMAX mm). That figure always "
                        "uses ONE scale for all its panels; default is a robust scale covering them all.")
    p.add_argument("--plot-dir", default="compare_models_output")
    p.add_argument("--antarctica-lat", type=float, default=-60.0,
                   help="Latitude cutoff for the 'land_ex_antarctica' region (default -60). Land "
                        "cells south of this are excluded from that region's stats and from "
                        "corr_land_ex_antarctica, because ZWDX there exceeds any physical integral "
                        "by tens of mm and dominates the land numbers. Set to -90 to disable.")
    args = p.parse_args()
    os.makedirs(args.plot_dir, exist_ok=True)

    models = {} if args.no_defaults else dict(DEFAULT_MODELS)
    if args.model:
        for name, path in args.model:
            models[name] = path
    if BASELINE_KEY not in models:
        raise SystemExit(f"Baseline model key '{BASELINE_KEY}' must be present in --model list.")
    other_keys = [k for k in models if k != BASELINE_KEY]
    print(f"Models: baseline={BASELINE_KEY!r}, comparisons={other_keys}")

    print(f"Opening WB2:  {args.wb2}")
    wb2 = xr.open_zarr(args.wb2)
    print(f"Opening ZWDX: {args.zwdx}")
    zwdx = xr.open_zarr(args.zwdx)["zenith_wet_delay"]

    print("Opening model prediction zarrs...")
    preds = {name: xr.open_zarr(path) for name, path in models.items()}

    # --- grid alignment: model grids are WB2/ZWDX's 721-lat grid minus the -90 pole row ---
    ref = preds[BASELINE_KEY]
    lat = ref.latitude.values
    lon = ref.longitude.values
    n_lat = len(lat)
    if not np.allclose(wb2.latitude.values[:n_lat], lat) or not np.allclose(wb2.longitude.values, lon):
        raise SystemExit("WB2 grid does not align with model grid via simple [:n_lat] slicing; needs interpolation.")
    if not np.allclose(zwdx.latitude.values[:n_lat], lat):
        raise SystemExit("ZWDX grid does not align with model grid via simple [:n_lat] slicing; needs interpolation.")
    for name, ds in preds.items():
        if not np.allclose(ds.latitude.values, lat) or not np.allclose(ds.longitude.values, lon):
            raise SystemExit(f"Model '{name}' grid does not match baseline grid.")

    # --- static fields, sliced to the model's 720-lat grid ---
    z_sfc = zio.load_surface_geopotential(wb2, n_lat=n_lat)
    land = zio.load_land_mask(wb2, n_lat=n_lat)
    # Antarctica is land, so it enters every land-masked number and every land correlation.
    # It is also where ZWDX is least believable (r = -12.2 mm in the mean, -21.5 on the
    # >2500 m plateau where true ZWD is a few mm, -50 in the worst cells), and those tail
    # cells sit far out on the r axis -- ideal leverage for a Pearson correlation.
    # Keep both regions so a land result can be checked against its ex-Antarctica twin.
    land_ex_ant = land & (lat > args.antarctica_lat)[:, None]

    levels_hpa, pressure_pa = ascending_levels()

    # --- shared timestamps across all sources ---
    time_sets = [zio.hour_set(zwdx.time.values), zio.hour_set(wb2.time.values)]
    time_sets += [zio.hour_set(ds.init_time.values) for ds in preds.values()]
    times = zio.restrict_to_shared(ref.init_time.values, *time_sets)
    n_shared = len(times)
    if args.every_n > 1:
        times = times[:: args.every_n]
    if args.limit_times:
        times = times[: args.limit_times]
    if not times:
        raise SystemExit("No shared timestamps across models + WB2 + ZWDX.")
    print(f"Processing {len(times)} of {n_shared} shared timestamps "
          f"({str(times[0])[:16]} .. {str(times[-1])[:16]}).")

    shape = (n_lat, len(lon))
    acc = {
        "Z": np.zeros(shape), "IqERA5": np.zeros(shape), "cnt": np.zeros(shape),
    }
    for name in models:
        acc[f"{name}_zwd_pred"] = np.zeros(shape)
        acc[f"{name}_Iq"] = np.zeros(shape)
        acc[f"{name}_q_lev"] = np.zeros((len(levels_hpa),) + shape)
        acc[f"{name}_cnt"] = np.zeros(shape)

    for i, t in enumerate(times):
        ts = np.datetime64(t)

        # --- ERA5 truth (sliced to model grid) ---
        sub = wb2.sel(time=ts).isel(latitude=slice(0, n_lat))
        q_e = sub["specific_humidity"].sel(level=levels_hpa).compute()
        t_e = sub["temperature"].sel(level=levels_hpa).compute()
        msl_e = sub["mean_sea_level_pressure"].compute()
        t2m_e = sub["2m_temperature"].compute()
        Iq_era5 = integrate_zwd(q_e, t_e, msl_e, z_sfc, t2m_e, pressure_pa).values

        # --- ZWDX truth (sliced to model grid) ---
        z_ext = zwdx.sel(time=np.datetime64(ts, "h")).isel(latitude=slice(0, n_lat)).compute().values

        valid_truth = np.isfinite(Iq_era5) & np.isfinite(z_ext)
        acc["IqERA5"] += np.where(valid_truth, Iq_era5, 0.0)
        acc["Z"] += np.where(valid_truth, z_ext, 0.0)
        acc["cnt"] += valid_truth

        # --- each model's prediction ---
        for name, ds in preds.items():
            m = ds.sel(init_time=ts).isel(lead_time=0)
            q_m = m["specific_humidity"].sel(level=levels_hpa).compute()
            t_m = m["temperature"].sel(level=levels_hpa).compute()
            msl_m = m["mean_sea_level_pressure"].compute()
            t2m_m = m["2m_temperature"].compute()
            zwd_m = m["zenith_wet_delay"].compute().values
            Iq_m = integrate_zwd(q_m, t_m, msl_m, z_sfc, t2m_m, pressure_pa).values

            valid_m = np.isfinite(zwd_m) & np.isfinite(Iq_m)
            acc[f"{name}_zwd_pred"] += np.where(valid_m, zwd_m, 0.0)
            acc[f"{name}_Iq"] += np.where(valid_m, Iq_m, 0.0)
            acc[f"{name}_cnt"] += valid_m
            q_vals = q_m.transpose("level", "latitude", "longitude").values
            acc[f"{name}_q_lev"] += np.where(np.isfinite(q_vals), q_vals, 0.0)

        if (i + 1) % 20 == 0:
            print(f"  processed {i + 1}/{len(times)}")

    cnt = np.where(acc["cnt"] > 0, acc["cnt"], np.nan)
    mean_Z = acc["Z"] / cnt
    mean_IqERA5 = acc["IqERA5"] / cnt
    r = mean_IqERA5 - mean_Z  # reference offset, recomputed on this window

    mean_zwd_pred, mean_Iq, mean_q_lev = {}, {}, {}
    for name in models:
        mcnt = np.where(acc[f"{name}_cnt"] > 0, acc[f"{name}_cnt"], np.nan)
        mean_zwd_pred[name] = acc[f"{name}_zwd_pred"] / mcnt
        mean_Iq[name] = acc[f"{name}_Iq"] / mcnt
        mean_q_lev[name] = acc[f"{name}_q_lev"] / len(times)  # cnt-per-level not tracked separately; q rarely NaN

    stats = {"n_times": len(times), "times_range": [str(times[0]), str(times[-1])]}

    stats["vs_zwdx"] = {}
    for name in models:
        diff_direct = mean_zwd_pred[name] - mean_Z
        diff_int = mean_Iq[name] - mean_Z
        stats["vs_zwdx"][name] = {
            "direct_pred": {
                "global": region_stats(diff_direct, lat),
                "land": region_stats(diff_direct, lat, spatialmask=land),
                "land_ex_antarctica": region_stats(diff_direct, lat, spatialmask=land_ex_ant),
                "ocean": region_stats(diff_direct, lat, spatialmask=~land),
            },
            "q_integrated": {
                "global": region_stats(diff_int, lat),
                "land": region_stats(diff_int, lat, spatialmask=land),
                "land_ex_antarctica": region_stats(diff_int, lat, spatialmask=land_ex_ant),
                "ocean": region_stats(diff_int, lat, spatialmask=~land),
            },
        }

    stats["antarctica_lat_cutoff"] = args.antarctica_lat
    stats["reference_offset_r_2020"] = {
        "global": region_stats(r, lat),
        "land": region_stats(r, lat, spatialmask=land),
        "land_ex_antarctica": region_stats(r, lat, spatialmask=land_ex_ant),
        "ocean": region_stats(r, lat, spatialmask=~land),
    }

    stats["delta_zwd_int_vs_r"] = {}
    delta_zwd_int = {}
    for name in other_keys:
        d = mean_Iq[name] - mean_Iq[BASELINE_KEY]
        delta_zwd_int[name] = d
        stats["delta_zwd_int_vs_r"][name] = {
            "corr_global": spatial_corr(d.ravel(), r.ravel()),
            "corr_land": spatial_corr(d.ravel(), r.ravel(), land.ravel()),
            "corr_land_ex_antarctica": spatial_corr(d.ravel(), r.ravel(), land_ex_ant.ravel()),
            "corr_ocean": spatial_corr(d.ravel(), r.ravel(), (~land).ravel()),
        }

    stats["delta_q_per_level"] = {}
    for name in other_keys:
        dq = mean_q_lev[name] - mean_q_lev[BASELINE_KEY]  # (level, lat, lon)
        per_level = {}
        for li, lev in enumerate(levels_hpa):
            per_level[str(int(lev))] = {
                "global_mean_kgkg": cos_weighted_mean(dq[li], lat),
                "land_mean_kgkg": cos_weighted_mean(dq[li], lat, land),
                "ocean_mean_kgkg": cos_weighted_mean(dq[li], lat, ~land),
            }
        stats["delta_q_per_level"][name] = per_level
        stats["delta_q_per_level"][f"{name}_flagged_levels"] = {
            str(lev): per_level[str(lev)] for lev in FLAGGED_LEVELS_HPA if str(lev) in per_level
        }

    stats_path = os.path.join(args.plot_dir, "compare_models_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print("\n===== Step 2c: model comparison vs ZWDX + reference offset r =====")
    print(json.dumps(stats, indent=2))

    # ---------------- plots ----------------
    # This figure is about the *correction* each run applied; the bias it is correcting
    # (r, and each model's own bias vs ZWDX) is an order of magnitude larger and gets its
    # own figure below, on its own shared scale.
    # layout="constrained", NOT tight_layout(): the map panels are cartopy GeoAxes with a
    # locked 2:1 aspect, and tight_layout cannot size fixed-aspect axes -- it collapses the
    # rows together until the second row's titles are drawn on top of the first row's maps.
    # It also reserves no space for a suptitle. Same fix as compare_zarrs.py.
    n_cols = max(len(other_keys), 2)
    fig, axes = plt.subplots(2, n_cols, figsize=(9 * n_cols, 9), layout="constrained",
                             subplot_kw={"projection": ccrs.PlateCarree()})
    fig.suptitle(f"Step 2c: Delta_zwd_int vs reference offset r  (2020, n={len(times)})\n"
                 "r > 0 = integral wetter than ZWDX, so a correcting model has Delta_zwd_int < 0 there",
                 fontsize=13)

    def panel_vmax(field):
        auto = symmetric_vmax(field, floor=0.5)
        if args.map_vmax is None:
            return auto, ""
        return args.map_vmax, (" (clipped)" if auto > args.map_vmax else "")

    for ci, name in enumerate(other_keys):
        col = ci
        d = delta_zwd_int[name]
        vmax_d, clipped = panel_vmax(d)
        map_panel(axes[0, col], d, f"Delta_zwd_int [{name} - {BASELINE_KEY}] [mm]{clipped}", "RdBu_r",
                  lat=lat, lon=lon, vmin=-vmax_d, vmax=vmax_d, borders=False, titlesize=10)

        axes[1, col].remove()
        axsc = fig.add_subplot(2, n_cols, n_cols + col + 1)
        # 0 = ocean, 1 = land, 2 = Antarctic land -- coloured apart because the Antarctic
        # points sit far out on the r axis and can set corr_land by themselves.
        region_code = np.where(land, np.where(land_ex_ant, 1, 2), 0)
        r_v, d_v, reg_v = subsample_scatter(r, d, max_pts=80_000, seed=0, extra=region_code)
        colours = np.array(["tab:blue", "tab:brown", "tab:orange"])[reg_v]
        axsc.scatter(r_v, d_v, s=0.3, alpha=0.08, c=colours)
        axsc.axhline(0, color="k", lw=0.5)
        axsc.axvline(0, color="k", lw=0.5)
        cg = stats["delta_zwd_int_vs_r"][name]["corr_global"]
        cl = stats["delta_zwd_int_vs_r"][name]["corr_land"]
        cle = stats["delta_zwd_int_vs_r"][name]["corr_land_ex_antarctica"]
        axsc.set_xlabel("r = I(q_ERA5) - ZWDX [mm]")
        axsc.set_ylabel(f"Delta_zwd_int [{name}-{BASELINE_KEY}] [mm]")
        axsc.set_title(f"corr_global={cg:.2f}  corr_land={cl:.2f}  "
                       f"corr_land(>{args.antarctica_lat:.0f}deg)={cle:.2f}\n"
                       "(brown=land, orange=Antarctic land, blue=ocean)", fontsize=9)

    for extra in range(len(other_keys), n_cols):
        axes[0, extra].remove()

    out = os.path.join(args.plot_dir, "compare_models.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure: {out}")
    print(f"Saved stats:  {stats_path}")

    # Delta_q per level line plot, split land vs ocean.
    #
    # The constraint is land-masked, so a *global* mean mixes the constrained land
    # correction with the unconstrained (and much smaller, differently-signed near the
    # surface) ocean one -- it can flip sign and read as if the correction goes the
    # wrong way. Plot the two regions separately instead of averaging over them; see
    # xai_paper_plan.md's Fig 3 gotcha for the incident this fixes.
    fig2, (ax_land, ax_ocean) = plt.subplots(1, 2, figsize=(11, 5), sharey=True,
                                             layout="constrained")
    for name in other_keys:
        line, = ax_land.plot(
            [stats["delta_q_per_level"][name][str(int(lev))]["land_mean_kgkg"] for lev in levels_hpa],
            levels_hpa, marker="o", label=f"{name} - {BASELINE_KEY}")
        ax_ocean.plot(
            [stats["delta_q_per_level"][name][str(int(lev))]["ocean_mean_kgkg"] for lev in levels_hpa],
            levels_hpa, marker="o", color=line.get_color(), label=f"{name} - {BASELINE_KEY}")
    for ax, region in ((ax_land, "land"), (ax_ocean, "ocean")):
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel("Delta_q (cos-lat weighted mean) [kg/kg]")
        ax.set_title(region)
    # Once, not per-axes: with sharey=True the two axes share one y-axis, so inverting
    # inside the loop above inverted it and then inverted it straight back -- which put
    # 1000 hPa at the top and the free troposphere at the bottom.
    ax_land.invert_yaxis()
    ax_land.set_ylabel("pressure level [hPa]")
    ax_land.legend(fontsize=8)
    fig2.suptitle("Delta_q per level, land vs ocean (the physics loss is land-masked)")
    fig2.supxlabel("Note: land and ocean panels use different x-axis scales — ocean is roughly an order of "
                   "magnitude smaller, not flat.", fontsize=9, color="0.35")
    out2 = os.path.join(args.plot_dir, "compare_models_delta_q_per_level.png")
    fig2.savefig(out2, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved figure: {out2}")

    # ---------------- bias vs ZWDX: the untrained offset and every model, one scale ----------------
    # All panels are (something) - ZWDX, so they are directly comparable: the first is the
    # bias with no model at all (ERA5's own q integrated), the rest are each run's integrated
    # ZWD. Reading across the row shows how much of the offset training actually removed.
    bias_panels = [("I(q_ERA5) - ZWDX   [reference offset r, no model]",
                    r, stats["reference_offset_r_2020"])]
    for name in [BASELINE_KEY] + other_keys:
        bias_panels.append((f"I(q_{name}) - ZWDX", mean_Iq[name] - mean_Z,
                            stats["vs_zwdx"][name]["q_integrated"]))

    # One colour scale for both variants (computed on the unmasked fields), so the
    # land-only figure can be read directly against the global one.
    vmax_b = args.bias_vmax if args.bias_vmax is not None else max(
        symmetric_vmax(f, floor=1.0) for _, f, _ in bias_panels)

    n_panels = len(bias_panels)
    ncols_b = min(3, n_panels)
    nrows_b = -(-n_panels // ncols_b)

    # (filename suffix, figure title, field transform, per-panel stats line)
    variants = [
        ("", "", lambda f: f,
         lambda st: (f"bias: global={st['global']['bias_mm']:.1f} land={st['land']['bias_mm']:.1f} "
                     f"ocean={st['ocean']['bias_mm']:.1f}   rmse_global={st['global']['rmse_mm']:.1f}")),
        ("_land", "  [land only]", lambda f: np.where(land, f, np.nan),
         lambda st: (f"bias_land={st['land']['bias_mm']:.1f}   "
                     f"rmse_land={st['land']['rmse_mm']:.1f}\n"
                     f"ex-Antarctica: bias={st['land_ex_antarctica']['bias_mm']:.1f}   "
                     f"rmse={st['land_ex_antarctica']['rmse_mm']:.1f}")),
    ]

    for suffix, title_extra, transform, statline in variants:
        # layout="constrained" (see the note on the first figure): with tight_layout the
        # second row's two-line panel titles were drawn over the bottom of the first row's
        # maps, illegibly, on top of Antarctica.
        fig3, axes3 = plt.subplots(nrows_b, ncols_b, figsize=(9 * ncols_b, 4.5 * nrows_b),
                                   layout="constrained",
                                   subplot_kw={"projection": ccrs.PlateCarree()}, squeeze=False)
        fig3.suptitle(f"Bias of the q-integrated ZWD vs ZWDX{title_extra}  (2020, n={len(times)}, "
                      f"shared colour scale +/-{vmax_b:.0f} mm)", fontsize=13)
        for i, (title, field, st) in enumerate(bias_panels):
            map_panel(axes3[i // ncols_b, i % ncols_b], transform(field),
                      f"{title} [mm]\n{statline(st)}", "RdBu_r", lat=lat, lon=lon,
                      vmin=-vmax_b, vmax=vmax_b, borders=False, titlesize=10)
        for j in range(n_panels, nrows_b * ncols_b):
            axes3[j // ncols_b, j % ncols_b].remove()

        out3 = os.path.join(args.plot_dir, f"compare_models_bias_vs_zwdx{suffix}.png")
        fig3.savefig(out3, dpi=150, bbox_inches="tight")
        plt.close(fig3)
        print(f"Saved figure: {out3}")


if __name__ == "__main__":
    main()
