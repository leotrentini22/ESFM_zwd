"""Step 1b of the ZWD physics-loss plan (see docs/zwd_physics_loss_plan.md).

Does the reference offset ``r = I(q_ERA5) - ZWDX`` (see ``reference_offset.py``,
Step 1) depend on the time of year, on top of the latitude/elevation dependence
Step 1 already measures?

Step 1 samples evenly across a full calendar year and reports one annual number per
region, so by construction it cannot tell a winter-driven bias from a summer-driven
one -- it can only report the average of the two. This script reruns the same
region breakdown *within* each of the four meteorological seasons, so e.g. the
Step-1 finding that ``r`` stays negative at high latitude even after the k2' fix
(``high >60``: +0.8mm global vs -6.5mm high-lat, 2018/n=48) can be read as "worse in
winter" or "negative year-round" rather than a single number.

Only the reduced k2' convention is computed -- ``zwdlib.physics``'s own default
since 2026-09-something, matching the training physics loss unconditionally.
``reference_offset.py``'s ``--also-legacy-k2`` comparison already answered "is k2 or
k2' correct" (k2' explains ~80-100% of r almost everywhere); that question is
settled and is not reopened here.

Season convention: DJF/MAM/JJA/SON are calendar-month groups *within the requested
--year* (DJF = Dec + Jan + Feb of that same year, not the meteorological year
spanning a Dec/Jan boundary into the next calendar year). This is a deliberate
simplification -- the seasonal *cycle* is what this measures, not which December
gets attributed to which winter -- and keeps every season's sample inside one
year's WB2/ZWDX overlap window with no edge cases at Jan 1.

Sample size: reference_offset.py's own convergence scan (n_times =
12/24/48/96/192, evenly spaced across the full year 2018; see
reference_offset_output/conv_n*/) gives, for k2':

    n_times   global   land_ex_ant   tropics   high>60
    12        +0.72    -0.14         1.90      -6.49
    24        +0.80    +0.09         1.93      -6.50
    48        +0.77    +0.02         1.91      -6.51
    96        +0.74    +0.004        1.82      -6.51
    192       +0.74    +0.004        1.83      -6.51   [mm]

By n=96 doubling to 192 moves every region by <=0.01mm -- fully converged. n=48 is
within ~0.09mm (~5% relative, the tropics column) of that, n=24 similar. That is a
sample spread evenly across 365 days; weather decorrelates on a synoptic timescale
of ~3-10 days, so a year holds roughly 365/5 ~= 70-90 *independent* draws, which is
exactly why the curve saturates around n=96 rather than needing hundreds more.  A
single season only spans ~90 days, i.e. ~90/5 ~= 18 independent draws -- past that,
more samples inside the same season are increasingly correlated with ones already
drawn, not new information -- so matching the annual n=96 here would oversample for
no precision gain.  `--n-times-per-season` therefore defaults to 24, matching Step
1's n=24 point (within ~0.1mm of the converged annual estimate) while comfortably
covering a season's independent-sample budget.

Run with:  ./launch.sh seasonal_offset.py [--year 2018] [--n-times-per-season 24]
"""

import argparse
import json
import os

import cartopy.crs as ccrs
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

from zwdlib import io as zio
from zwdlib.physics import G, K2_PRIME, ascending_levels, integrate_zwd
from zwdlib.plots import map_panel, symmetric_vmax
from zwdlib.regions import build_spatial_regions, lat_band_masks
from zwdlib.stats import cos_weighted_mean, region_stats

SEASON_MONTHS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}


def main():
    p = argparse.ArgumentParser(
        description="Seasonal breakdown of the ZWD reference offset (r = I(q_ERA5) - ZWDX)")
    p.add_argument("--wb2", default=zio.WB2_DEFAULT, help="WeatherBench2 original zarr (ERA5 state)")
    p.add_argument("--zwdx", default=zio.ZWDX_DEFAULT, help="ZWDX label zarr (zenith_wet_delay)")
    p.add_argument("--year", type=int, default=2018, help="Year to sample (within train range)")
    p.add_argument("--n-times-per-season", type=int, default=24,
                   help="Evenly-spaced timestamps to sample within each season. See module "
                        "docstring for why 24 (Step 1's converged annual n_times). [default: 24]")
    p.add_argument("--plot-dir", default="seasonal_offset_output")
    p.add_argument("--antarctica-lat", type=float, default=-60.0,
                   help="Same convention as reference_offset.py --antarctica-lat. [default: -60]")
    args = p.parse_args()
    os.makedirs(args.plot_dir, exist_ok=True)

    print(f"Opening WB2:  {args.wb2}")
    wb2 = xr.open_zarr(args.wb2)
    print(f"Opening ZWDX: {args.zwdx}")
    zwdx = xr.open_zarr(args.zwdx)["zenith_wet_delay"]

    lat = wb2.latitude.values
    lon = wb2.longitude.values

    # --- static fields (load once, shared across all seasons) ---
    z_sfc = zio.load_surface_geopotential(wb2)
    elev = (z_sfc / G).values
    land = zio.load_land_mask(wb2)
    spatial_regions, _ = build_spatial_regions(lat, elev, land, args.antarctica_lat)
    bands = lat_band_masks(lat)

    levels_hpa, pressure_pa = ascending_levels()

    wb2_t = wb2.time.values
    wb2_months = pd.DatetimeIndex(wb2_t).month
    wb2_years = pd.DatetimeIndex(wb2_t).year
    in_year = wb2_years == args.year
    zwdx_hours = zio.hour_set(zwdx.time.values)

    shape = (len(lat), len(lon))

    def sample_season_times(months):
        pool = wb2_t[in_year & np.isin(wb2_months, months)]
        pool = np.sort(pool)
        if len(pool) == 0:
            return []
        n = min(args.n_times_per_season, len(pool))
        sel = pool[np.linspace(0, len(pool) - 1, n).astype(int)]
        return zio.restrict_to_shared(sel, zwdx_hours)

    def accumulate(times):
        """Same accumulation as reference_offset.py's main loop, k2' only."""
        acc_int = np.zeros(shape)
        acc_ext = np.zeros(shape)
        acc_cnt = np.zeros(shape)
        for i, t in enumerate(times):
            ts = np.datetime64(t)
            sub = wb2.sel(time=ts)
            q = sub["specific_humidity"].sel(level=levels_hpa).compute()
            temp = sub["temperature"].sel(level=levels_hpa).compute()
            msl = sub["mean_sea_level_pressure"].compute()
            t2m = sub["2m_temperature"].compute()

            zwd_est = integrate_zwd(q, temp, msl, z_sfc, t2m, pressure_pa, ps=None).values

            ext = zwdx.sel(time=np.datetime64(ts, "h")).compute()
            if len(ext.latitude) != len(lat) or not np.allclose(ext.latitude.values, lat, atol=0.02):
                ext = ext.interp(latitude=lat, longitude=lon, method="linear")
            ext = ext.values

            valid = np.isfinite(zwd_est) & np.isfinite(ext)
            acc_int += np.where(valid, zwd_est, 0.0)
            acc_ext += np.where(valid, ext, 0.0)
            acc_cnt += valid
        cnt = np.where(acc_cnt > 0, acc_cnt, np.nan)
        return acc_int / cnt, acc_ext / cnt

    region_names = list(spatial_regions) + list(bands)
    table_bias = {name: {} for name in region_names}
    table_rmse = {name: {} for name in region_names}
    season_stats = {}
    r_by_season = {}

    for season, months in SEASON_MONTHS.items():
        times = sample_season_times(months)
        print(f"\n--- {season} (months {months}): "
              f"{len(times)}/{args.n_times_per_season} timestamps in {args.year} ---")
        if not times:
            print(f"  WARNING: no overlapping timestamps for {season} {args.year}; skipping.")
            continue
        mean_int, mean_ext = accumulate(times)
        r = mean_int - mean_ext
        r_by_season[season] = r

        stats = {name: region_stats(r, lat, spatialmask=mask) for name, mask in spatial_regions.items()}
        stats.update({name: region_stats(r, lat, latmask=mask) for name, mask in bands.items()})
        season_stats[season] = {"n_times": len(times), "region_stats": stats}
        for name in region_names:
            table_bias[name][season] = stats[name]["bias_mm"]
            table_rmse[name][season] = stats[name]["rmse_mm"]

    stats_out = {
        "year": args.year, "n_times_per_season": args.n_times_per_season, "k2": K2_PRIME,
        "seasons": season_stats,
        "region_x_season_bias_mm": table_bias,
        "region_x_season_rmse_mm": table_rmse,
    }
    stats_path = os.path.join(args.plot_dir, "seasonal_offset_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats_out, f, indent=2)

    # ---------------- printed table ----------------
    seasons_present = [s for s in SEASON_MONTHS if s in season_stats]
    print(f"\n===== r = I(q_ERA5) - ZWDX by region x season, k2'={K2_PRIME:.2f}, "
          f"{args.year}, n={args.n_times_per_season}/season (cos-lat weighted bias [mm]) =====")
    header = f"{'region':<24}" + "".join(f"{s:>10}" for s in seasons_present) + f"{'annual~':>10}"
    print(header)
    for name in region_names:
        row = table_bias[name]
        annual_mean = float(np.mean([row[s] for s in seasons_present]))
        print(f"{name:<24}" + "".join(f"{row[s]:>10.2f}" for s in seasons_present)
              + f"{annual_mean:>10.2f}")
    print("(annual~ is the unweighted mean of the season columns, not a re-derivation of "
          "reference_offset.py's own n_times-weighted annual estimate -- expect it close "
          "but not identical.)")

    # ---------------- plots ----------------
    # Heatmap: region x season bias, one shared diverging scale.
    n_regions = len(region_names)
    mat = np.array([[table_bias[name][s] for s in seasons_present] for name in region_names])
    vmax = max(1.0, np.nanmax(np.abs(mat)))
    fig, ax = plt.subplots(figsize=(2.0 + 1.6 * len(seasons_present), 0.4 * n_regions + 1.5))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(seasons_present)), seasons_present)
    ax.set_yticks(range(n_regions), region_names)
    for i in range(n_regions):
        for j in range(len(seasons_present)):
            ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=7)
    ax.set_title(f"r [mm] by region x season (k2', {args.year}, n={args.n_times_per_season}/season)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="bias_mm")
    fig.tight_layout()
    heatmap_path = os.path.join(args.plot_dir, f"seasonal_offset_heatmap_{args.year}.png")
    fig.savefig(heatmap_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Maps: r for each season, one shared scale.
    fig2, axes = plt.subplots(1, len(seasons_present), figsize=(5.0 * len(seasons_present), 4.2),
                              subplot_kw={"projection": ccrs.PlateCarree()})
    if len(seasons_present) == 1:
        axes = [axes]
    vmax_map = max(symmetric_vmax(r, floor=1.0) for r in r_by_season.values())
    for ax, season in zip(axes, seasons_present):
        map_panel(ax, r_by_season[season], f"{season}  r [mm]", "RdBu_r",
                  lat=lat, lon=lon, vmin=-vmax_map, vmax=vmax_map, borders=False, titlesize=11)
    fig2.suptitle(f"ZWD reference offset r by season (k2', {args.year})", fontsize=13)
    fig2.tight_layout()
    maps_path = os.path.join(args.plot_dir, f"seasonal_offset_maps_{args.year}.png")
    fig2.savefig(maps_path, dpi=150, bbox_inches="tight")
    plt.close(fig2)

    print(f"\nSaved stats:   {stats_path}")
    print(f"Saved heatmap: {heatmap_path}")
    print(f"Saved maps:    {maps_path}")


if __name__ == "__main__":
    main()
