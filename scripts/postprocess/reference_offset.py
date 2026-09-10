"""Step 1 of the ZWD physics-loss plan (see docs/zwd_physics_loss_plan.md).

Compute and characterise the *reference offset*

    r = I(q_ERA5) - Z

where I(.) is the 13-level wet-refractivity integrator used by the training
physics loss (utils/physics_zwd.py, numpy twin in zwdlib/physics.py) applied to
the ERA5 target state, and Z is the GNSS-informed ZWDX label. Both are ERA5-derived,
so r bundles two effects we want to tell apart:

  (a) integration-scheme artifact  -> expected to correlate with orography / the
      surface-pressure treatment (boundary layer, column truncation).
  (b) genuine ERA5-q bias vs GNSS  -> expected to correlate with humid regimes
      (tropics, monsoon, deserts), i.e. the signal the loss should inject into q.

This script quantifies r globally / over land / high terrain / by latitude band and
correlates the time-mean r with surface elevation, |lat| and the ZWD magnitude, so
we can read off which effect dominates before investing in more training runs.

It also recomputes r with the *true* ERA5 surface pressure (WB2 `surface_pressure`)
instead of the loss's MSLP-based estimate, to attribute how much of (a) is just the
surface-pressure estimation.

  (c) refractivity-constant convention -> a third candidate, added 2026-09-01. The
      integrator uses the *full* k2 = 70.4, but an operational GNSS ZWD (ZTD minus
      a ZHD computed from total surface pressure) is defined against the *reduced*
      k2' = k2 - (Mw/Md)*k1 ~= 22.13. Under `--reduced-k2` (default on) the same r is
      recomputed with k2', so the two can be compared directly: whatever the switch
      removes from r was never GNSS signal, it was a convention mismatch.

Run with:  ./launch.sh reference_offset.py [--year 2018] [--n-times 48] [--no-reduced-k2]
"""

import argparse
import json
import os

import cartopy.crs as ccrs
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

from zwdlib import io as zio
from zwdlib.physics import G, K2, K2_PRIME, ascending_levels, integrate_zwd
from zwdlib.plots import map_panel, subsample_scatter, symmetric_vmax
from zwdlib.stats import cos_weighted_mean, region_stats, spatial_corr


def main():
    p = argparse.ArgumentParser(description="ZWD reference-offset (r = I(q_ERA5) - ZWDX) analysis")
    p.add_argument("--wb2", default=zio.WB2_DEFAULT, help="WeatherBench2 original zarr (ERA5 state)")
    p.add_argument("--zwdx", default=zio.ZWDX_DEFAULT, help="ZWDX label zarr (zenith_wet_delay)")
    p.add_argument("--year", type=int, default=2018, help="Year to sample (within train range)")
    p.add_argument("--n-times", type=int, default=48, help="Evenly-spaced timestamps to sample across the year")
    p.add_argument("--plot-dir", default="reference_offset_output")
    p.add_argument("--antarctica-lat", type=float, default=-60.0,
                   help="Latitude cutoff separating the 'land_ex_antarctica' and "
                        "'antarctica' regions (default -60). Land cells south of this "
                        "are a high-leverage cluster: ZWDX there exceeds any physical "
                        "integral by tens of mm, pulling land r negative. Set to -90 to "
                        "put all land in land_ex_antarctica.")
    p.add_argument("--reduced-k2", action=argparse.BooleanOptionalAction, default=True,
                   help="Also recompute r with the reduced refractivity constant "
                        f"k2' = {K2_PRIME:.3f} (vs the full k2 = {K2}), which is the "
                        "constant matching a GNSS ZWD defined as ZTD - ZHD(total ps). "
                        "Adds one extra integration per timestep. [default: on]")
    args = p.parse_args()
    os.makedirs(args.plot_dir, exist_ok=True)

    print(f"Opening WB2:  {args.wb2}")
    wb2 = xr.open_zarr(args.wb2)
    print(f"Opening ZWDX: {args.zwdx}")
    zwdx = xr.open_zarr(args.zwdx)["zenith_wet_delay"]

    lat = wb2.latitude.values
    lon = wb2.longitude.values

    # --- static fields (load once) ---
    z_sfc = zio.load_surface_geopotential(wb2)
    elev = (z_sfc / G).values                         # surface elevation [m]
    land = zio.load_land_mask(wb2)

    # Antarctica is land, so it enters every land number and can carry them on its own:
    # south of ~60S ZWDX sits well above any physical integral, which drags land r
    # *negative*. Split it out so the land figure can be read with and without it.
    # Same convention and default as compare_models.py's --antarctica-lat.
    south = (lat <= args.antarctica_lat)[:, None]
    land_ex_ant = land & ~south
    antarctica = land & south

    # --- choose sample times present in both datasets ---
    wb2_t = wb2.time.values
    in_year = (wb2_t >= np.datetime64(f"{args.year}-01-01")) & (wb2_t < np.datetime64(f"{args.year + 1}-01-01"))
    wb2_year = wb2_t[in_year]
    sel = wb2_year[np.linspace(0, len(wb2_year) - 1, args.n_times).astype(int)]
    times = zio.restrict_to_shared(sel, zio.hour_set(zwdx.time.values))
    print(f"Sampling {len(times)} timestamps in {args.year} (requested {args.n_times}).")
    if not times:
        raise SystemExit("No overlapping timestamps between WB2 and ZWDX for the chosen year.")

    levels_hpa, pressure_pa = ascending_levels()

    # --- running accumulators over sampled times ---
    shape = (len(lat), len(lon))
    acc = {k: np.zeros(shape) for k in ("int", "int_trueps", "int_k2p", "ext", "cnt")}

    for i, t in enumerate(times):
        ts = np.datetime64(t)
        sub = wb2.sel(time=ts)
        q = sub["specific_humidity"].sel(level=levels_hpa).compute()
        temp = sub["temperature"].sel(level=levels_hpa).compute()
        msl = sub["mean_sea_level_pressure"].compute()
        t2m = sub["2m_temperature"].compute()
        ps_true = sub["surface_pressure"].compute()

        zwd_est = integrate_zwd(q, temp, msl, z_sfc, t2m, pressure_pa, ps=None).values
        zwd_true = integrate_zwd(q, temp, msl, z_sfc, t2m, pressure_pa, ps=ps_true).values
        # Same estimated-ps path as zwd_est, only the e/T refractivity constant differs,
        # so (zwd_est - zwd_k2p) isolates the convention effect with nothing else moving.
        zwd_k2p = (integrate_zwd(q, temp, msl, z_sfc, t2m, pressure_pa, ps=None,
                                 k2=K2_PRIME).values if args.reduced_k2 else None)

        ext = zwdx.sel(time=np.datetime64(ts, "h")).compute()
        if len(ext.latitude) != len(lat) or not np.allclose(ext.latitude.values, lat, atol=0.02):
            ext = ext.interp(latitude=lat, longitude=lon, method="linear")
        ext = ext.values

        valid = np.isfinite(zwd_est) & np.isfinite(ext)
        acc["int"] += np.where(valid, zwd_est, 0.0)
        acc["int_trueps"] += np.where(valid, zwd_true, 0.0)
        if zwd_k2p is not None:
            acc["int_k2p"] += np.where(valid, zwd_k2p, 0.0)
        acc["ext"] += np.where(valid, ext, 0.0)
        acc["cnt"] += valid
        if (i + 1) % 10 == 0:
            print(f"  processed {i + 1}/{len(times)}")

    cnt = np.where(acc["cnt"] > 0, acc["cnt"], np.nan)
    mean_int = acc["int"] / cnt
    mean_int_trueps = acc["int_trueps"] / cnt
    mean_ext = acc["ext"] / cnt
    r = mean_int - mean_ext                      # reference offset (estimated ps, = loss)
    r_trueps = mean_int_trueps - mean_ext        # with true surface pressure
    mean_int_k2p = acc["int_k2p"] / cnt if args.reduced_k2 else None
    r_k2p = mean_int_k2p - mean_ext if args.reduced_k2 else None   # with reduced k2'

    # ---------------- statistics ----------------
    highterr = elev > 1000.0

    # `highterr` and `antarctica` overlap heavily -- most of the East Antarctic plateau
    # is >1000 m -- so neither one alone says whether elevation matters *independently*
    # of the ice sheet. Split land three ways on (Antarctica, elevation) so the two
    # effects can be read apart:
    #   land_lowterr_ex_ant : the cleanest sample, no ice sheet and no orography
    #   land_highterr_ex_ant: high terrain that is NOT Antarctica
    # If r is positive in the first and negative in the second, elevation carries a
    # real signal of its own; if the second is ~0, the negative high-terrain number was
    # Antarctica all along.
    land_lowterr_ex_ant = land_ex_ant & ~highterr
    land_highterr_ex_ant = land_ex_ant & highterr

    # Elevation bands over non-Antarctic land. The aggregate ">1000 m" number cannot
    # answer where to put a training mask's threshold: if the bias is concentrated
    # above ~2000 m then a 2000 m cut removes it while keeping nearly every GNSS
    # station (only 3 % sit above 2000 m, vs 14 % above 1000 m), and the choice is
    # free. If the 1000-2000 m band is just as biased, it is a real trade-off between
    # a clean constraint and observational coverage. Measure, do not assume.
    elev_bands = {
        "elev_0-500m": (0.0, 500.0), "elev_500-1000m": (500.0, 1000.0),
        "elev_1000-2000m": (1000.0, 2000.0), "elev_2000-3000m": (2000.0, 3000.0),
        "elev_>3000m": (3000.0, 1e9),
    }
    elev_masks = {n: land_ex_ant & (elev > lo) & (elev <= hi)
                  for n, (lo, hi) in elev_bands.items()}
    bands = {"tropics |lat|<30": np.abs(lat) < 30,
             "mid 30-60": (np.abs(lat) >= 30) & (np.abs(lat) < 60),
             "high >60": np.abs(lat) >= 60}

    stats = {
        "year": args.year, "n_times": len(times),
        "mean_ext_mm": cos_weighted_mean(mean_ext, lat),
        "mean_int_mm": cos_weighted_mean(mean_int, lat),
        "r_estimated_ps": {
            "global": region_stats(r, lat),
            "land": region_stats(r, lat, spatialmask=land),
            "land_ex_antarctica": region_stats(r, lat, spatialmask=land_ex_ant),
            "land_lowterr_ex_ant": region_stats(r, lat, spatialmask=land_lowterr_ex_ant),
            "land_highterr_ex_ant": region_stats(r, lat, spatialmask=land_highterr_ex_ant),
            "antarctica": region_stats(r, lat, spatialmask=antarctica),
            **{n: region_stats(r, lat, spatialmask=m) for n, m in elev_masks.items()},
            "ocean": region_stats(r, lat, spatialmask=~land),
            "high_terrain_>1000m": region_stats(r, lat, spatialmask=highterr),
            **{name: region_stats(r, lat, latmask=mask) for name, mask in bands.items()},
        },
        "r_true_ps": {"global": region_stats(r_trueps, lat),
                      "high_terrain_>1000m": region_stats(r_trueps, lat, spatialmask=highterr)},
        # Cos-weighted area share of each land sub-region, as a fraction of ALL land.
        # Without these a reader cannot tell whether a large regional r moves the land
        # mean or is a rounding error on a sliver of grid cells -- Antarctica is the
        # cautionary case: a big number on a small area that still dominates.
        "land_area_frac": {
            name: float(cos_weighted_mean(m.astype(float), lat)
                        / cos_weighted_mean(land.astype(float), lat))
            for name, m in [("land_ex_antarctica", land_ex_ant),
                            ("land_lowterr_ex_ant", land_lowterr_ex_ant),
                            ("land_highterr_ex_ant", land_highterr_ex_ant),
                            ("antarctica", antarctica)]
                           + list(elev_masks.items())
        },
    }

    # --- (c) refractivity-constant convention ---------------------------------------
    # The same r, integrated with the reduced k2' instead of the full k2. Everything
    # else (ps path, levels, dp, label) is identical, so the difference between the two
    # blocks is purely the convention. Read `delta_mm` as "how much of r was never GNSS
    # signal": if r_reduced_k2 collapses towards 0, r was largely a constants artifact.
    if args.reduced_k2:
        # 2D masks so region_stats and cos_weighted_mean can share the same regions.
        as2d = lambda m1d: np.broadcast_to(m1d[:, None], r.shape)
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
            **{name: as2d(mask) for name, mask in bands.items()},
        }
        d_int = mean_int_k2p - mean_int          # always negative: k2' < k2
        stats["r_reduced_k2"] = {name: region_stats(r_k2p, lat, spatialmask=m)
                                 for name, m in regions.items()}
        stats["k2_convention"] = {
            "k2_full": K2, "k2_reduced": K2_PRIME,
            "mean_int_k2_full_mm": stats["mean_int_mm"],
            "mean_int_k2_reduced_mm": cos_weighted_mean(mean_int_k2p, lat),
            # Per-region effect of the switch on the integral, and hence on r one-for-one.
            "delta_int_mm": {name: cos_weighted_mean(d_int, lat, m)
                             for name, m in regions.items()},
            "delta_int_frac": {name: (cos_weighted_mean(d_int, lat, m)
                                      / cos_weighted_mean(mean_int, lat, m))
                               for name, m in regions.items()},
        }

    # --- correlations of time-mean r with candidate drivers (artifact vs signal) ---
    rf = r.ravel()
    abslat2d = np.broadcast_to(np.abs(lat)[:, None], r.shape).ravel()
    stats["correlations_of_r"] = {
        "vs_elevation": spatial_corr(rf, elev.ravel()),          # high => artifact (a)
        "vs_abs_lat": spatial_corr(rf, abslat2d),                # tropics-heavy => signal (b)
        "vs_zwd_magnitude": spatial_corr(rf, mean_ext.ravel()),  # scales with humidity => signal (b)
        "vs_elevation_land_only": spatial_corr(rf, elev.ravel(), land.ravel()),
    }

    stats_path = os.path.join(args.plot_dir, "reference_offset_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print("\n===== reference offset r = I(q_ERA5) - ZWDX (cos-lat weighted) =====")
    print(json.dumps(stats, indent=2))

    # ---------------- plots ----------------
    fig, axes = plt.subplots(2, 3, figsize=(20, 9),
                             subplot_kw={"projection": ccrs.PlateCarree()})
    fig.suptitle(f"ZWD reference offset  r = I(q_ERA5) - ZWDX   ({args.year}, n={len(times)})", fontsize=13)
    vmax_z = float(np.nanquantile(mean_ext, 0.98))
    vmax_r = symmetric_vmax(r, floor=1.0)

    def panel(ax, d, title, cmap, vmin=None, vmax=None):
        map_panel(ax, d, title, cmap, lat=lat, lon=lon, vmin=vmin, vmax=vmax,
                  borders=False, titlesize=10)

    panel(axes[0, 0], mean_ext, "ZWDX label Z [mm]", "Blues", 0, vmax_z)
    panel(axes[0, 1], mean_int, "Integrated I(q_ERA5) [mm]", "Blues", 0, vmax_z)
    panel(axes[0, 2], r, "Offset r (est. ps) [mm]", "RdBu_r", -vmax_r, vmax_r)
    panel(axes[1, 0], np.where(land, r, np.nan), "r over land [mm]", "RdBu_r", -vmax_r, vmax_r)
    panel(axes[1, 1], r_trueps, "r with TRUE ps [mm]", "RdBu_r", -vmax_r, vmax_r)

    # scatter r vs elevation (artifact tell)
    axes[1, 2].remove()
    axsc = fig.add_subplot(2, 3, 6)
    elev_v, r_v = subsample_scatter(elev, r, max_pts=80_000, seed=0)
    axsc.scatter(elev_v, r_v, s=0.3, alpha=0.08)
    axsc.axhline(0, color="k", lw=0.5)
    axsc.set_xlabel("surface elevation [m]")
    axsc.set_ylabel("r [mm]")
    axsc.set_title(f"r vs elevation (corr={stats['correlations_of_r']['vs_elevation']:.2f})")

    fig.tight_layout()
    out = os.path.join(args.plot_dir, f"zwd_reference_offset_{args.year}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure: {out}")
    print(f"Saved stats:  {stats_path}")

    # --- the two conventions side by side, on one shared scale ---
    if args.reduced_k2:
        fig2, ax2 = plt.subplots(1, 2, figsize=(14, 4.2),
                                 subplot_kw={"projection": ccrs.PlateCarree()})
        fig2.suptitle(f"Reference offset r under both refractivity conventions "
                      f"({args.year}, n={len(times)})", fontsize=12)
        panel(ax2[0], r, f"r with full k2={K2} [mm]", "RdBu_r", -vmax_r, vmax_r)
        panel(ax2[1], r_k2p, f"r with reduced k2'={K2_PRIME:.2f} [mm]",
              "RdBu_r", -vmax_r, vmax_r)
        fig2.tight_layout()
        out2 = os.path.join(args.plot_dir, f"zwd_reference_offset_k2_{args.year}.png")
        fig2.savefig(out2, dpi=150, bbox_inches="tight")
        plt.close(fig2)
        print(f"Saved figure: {out2}")

        print("\n----- refractivity-constant convention: r both ways [mm] -----")
        print(f"{'region':<22}{'r (k2)':>10}{'r (k2p)':>10}{'delta I':>10}{'delta %':>9}")
        for name in stats["r_reduced_k2"]:
            print(f"{name:<22}"
                  f"{stats['r_estimated_ps'][name]['bias_mm']:>10.2f}"
                  f"{stats['r_reduced_k2'][name]['bias_mm']:>10.2f}"
                  f"{stats['k2_convention']['delta_int_mm'][name]:>10.2f}"
                  f"{100 * stats['k2_convention']['delta_int_frac'][name]:>9.2f}")


if __name__ == "__main__":
    main()
