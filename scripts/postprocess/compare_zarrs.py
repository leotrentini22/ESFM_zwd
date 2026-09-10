"""Compare ZWD from Aurora predictions against target ground truth.

Three ZWD sources are compared against the target's zenith_wet_delay:
  1. Prediction integrated  — ZWD from vertically integrating predicted q, T profiles
  2. Prediction predicted   — ZWD directly predicted by the model
  3. Baseline integrated    — ZWD from vertically integrating baseline q, T profiles

Run with:
    ./launch.sh compare_zarrs.py --pred pred.zarr --target target.zarr \
        [--baseline baseline.zarr] [--static static_vars.nc] [--every-n N]
"""

import argparse
import os

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from zwdlib import io as zio
from zwdlib.physics import PRESSURE_LEVELS_HPA, compute_zwd_integrated
from zwdlib.plots import add_map_axes, map_panel, subsample_scatter, symmetric_vmax
from zwdlib.stats import error_stats


# ============================================================
# STRUCTURE CHECK
# ============================================================
def check_structure(ds: xr.Dataset, label: str = "") -> tuple:
    """
    Verify the zarr has the required variables and dimensions.

    Returns:
        (ok, has_zwd): ok=True if minimum required vars exist,
                       has_zwd=True if zenith_wet_delay is present.
    """
    ok = True
    prefix = f"[{label}] " if label else ""

    required_atmos = {"specific_humidity": ("init_time", "lead_time", "level", "latitude", "longitude"),
                      "temperature":       ("init_time", "lead_time", "level", "latitude", "longitude")}
    required_surf  = {"mean_sea_level_pressure": ("init_time", "lead_time", "latitude", "longitude")}
    optional_surf  = {"zenith_wet_delay":        ("init_time", "lead_time", "latitude", "longitude")}

    for var, expected_dims in {**required_atmos, **required_surf}.items():
        if var not in ds.data_vars:
            print(f"  {prefix}FAIL: Missing required variable '{var}'")
            ok = False
            continue
        actual = tuple(ds[var].dims)
        if actual != expected_dims:
            print(f"  {prefix}WARN: '{var}' dims {actual}, expected {expected_dims}")
        else:
            print(f"  {prefix}OK  : '{var}' {actual} shape={ds[var].shape}")

    has_zwd = False
    for var, expected_dims in optional_surf.items():
        if var not in ds.data_vars:
            print(f"  {prefix}INFO: '{var}' not present")
        else:
            has_zwd = True
            actual = tuple(ds[var].dims)
            if actual != expected_dims:
                print(f"  {prefix}WARN: '{var}' dims {actual}, expected {expected_dims}")
            else:
                print(f"  {prefix}OK  : '{var}' {actual} shape={ds[var].shape}")

    if "level" in ds.coords:
        levels = ds.level.values.astype(float)
        if levels.max() > 2000:
            print(f"  {prefix}INFO: Levels appear to be in Pa, will convert to hPa internally.")
        elif np.allclose(np.sort(levels), np.sort(PRESSURE_LEVELS_HPA)):
            print(f"  {prefix}OK  : Pressure levels match Aurora 13-level config (hPa).")
        else:
            print(f"  {prefix}WARN: Unexpected pressure levels: {levels}")

    if "specific_humidity" in ds:
        q_sample = ds["specific_humidity"].isel(init_time=0, lead_time=0)
        qmin, qmax = float(q_sample.min()), float(q_sample.max())
        if qmin < -1e-6:
            print(f"  {prefix}WARN: specific_humidity has negative values (min={qmin:.2e})")
        print(f"  {prefix}INFO: q range [{qmin:.2e}, {qmax:.2e}] kg/kg")

    if has_zwd:
        zwd_sample = ds["zenith_wet_delay"].isel(init_time=0, lead_time=0)
        zwdmin, zwdmax = float(zwd_sample.min()), float(zwd_sample.max())
        print(f"  {prefix}INFO: zenith_wet_delay range [{zwdmin:.1f}, {zwdmax:.1f}] mm")
        if zwdmax < 1.0:
            print(f"  {prefix}WARN: ZWD values < 1 — might be in meters, not mm?")

    return ok, has_zwd


# ============================================================
# STATISTICS
# ============================================================
def print_stats(sources: dict, zwd_target: xr.DataArray):
    """
    Print comparison statistics for all sources against target ZWD.

    Args:
        sources: dict of {label: xr.DataArray} for each ZWD source.
        zwd_target: target ground-truth ZWD.
    """
    print("\n" + "=" * 70)
    print("ZWD COMPARISON AGAINST TARGET")
    print("=" * 70)

    print(f"\n  Target ZWD: mean={float(zwd_target.mean()):.2f} mm, "
          f"std={float(zwd_target.std()):.2f} mm")

    for label, zwd in sources.items():
        zwd_aligned, tgt_aligned = xr.align(zwd, zwd_target, join="inner")
        stats = error_stats(zwd_aligned, tgt_aligned)
        print(f"\n  {label}:")
        print(f"    mean={float(zwd_aligned.mean()):.2f} mm, std={float(zwd_aligned.std()):.2f} mm")
        print(f"    Bias: {stats['bias']:+.2f} mm | RMSE: {stats['rmse']:.2f} mm | "
              f"STD: {stats['std']:.2f} mm | Corr: {stats['corr']:.4f}")

    # Per-timestep table
    spatial = ["latitude", "longitude"]
    ref_source = sources[list(sources.keys())[0]]
    ref_aligned, tgt_aligned = xr.align(ref_source, zwd_target, join="inner")
    diff = ref_aligned - tgt_aligned

    n_init = diff.sizes.get("init_time", 1)
    n_lead = diff.sizes.get("lead_time", 1)
    n_total = n_init * n_lead

    if n_total > 1:
        # Build per-timestep stats for all sources
        source_ts = {}
        for label, zwd in sources.items():
            zwd_al, tgt_al = xr.align(zwd, zwd_target, join="inner")
            d = zwd_al - tgt_al
            source_ts[label] = {
                "bias": d.mean(dim=spatial),
                "rmse": np.sqrt((d ** 2).mean(dim=spatial)),
            }

        labels_short = [l[:20] for l in sources.keys()]
        header_parts = [f"{'init_time':<22s} {'lead_time':>9s}"]
        for ls in labels_short:
            header_parts.append(f"{'Bias(':>7s}{ls}{')':<1s}")
            header_parts.append(f"{'RMSE(':>7s}{ls}{')':<1s}")
        print(f"\n  {'  '.join(header_parts)}")
        print("  " + "-" * (30 + 20 * len(sources)))

        max_rows = 50
        show_all = n_total <= max_rows

        for ii in range(n_init):
            for li in range(n_lead):
                flat_idx = ii * n_lead + li
                if not show_all and max_rows // 2 <= flat_idx < n_total - max_rows // 2:
                    if flat_idx == max_rows // 2:
                        print(f"  ... ({n_total - max_rows} rows omitted) ...")
                    continue

                init_label = str(diff.init_time.values[ii])[:16]
                lead_label = str(diff.lead_time.values[li])
                parts = [f"  {init_label:<22s} {lead_label:>9s}"]
                for label in sources.keys():
                    b = float(source_ts[label]["bias"].isel(init_time=ii, lead_time=li))
                    r = float(source_ts[label]["rmse"].isel(init_time=ii, lead_time=li))
                    parts.append(f"  {b:>+8.2f}  {r:>8.2f}")
                print("".join(parts))

    print("=" * 70)


# ============================================================
# PLOTTING
# ============================================================
def plot_per_source(label: str, zwd_source: xr.DataArray, zwd_target: xr.DataArray,
                    save_dir: str):
    """
    Per-source diagnostic plots against target: mean bias map, RMSE map,
    time series, scatter.  Maps use cartopy with coastlines.
    """
    zwd_src, zwd_tgt = xr.align(zwd_source, zwd_target, join="inner")
    diff = zwd_src - zwd_tgt

    time_dims = [d for d in diff.dims if d in ("init_time", "lead_time")]
    spatial_dims = [d for d in diff.dims if d in ("latitude", "longitude")]

    mean_src_map  = zwd_src.mean(dim=time_dims)
    mean_tgt_map  = zwd_tgt.mean(dim=time_dims)
    mean_bias_map = diff.mean(dim=time_dims)
    rmse_map      = np.sqrt((diff ** 2).mean(dim=time_dims))

    fig = plt.figure(figsize=(18, 10), layout="constrained")
    gs = GridSpec(2, 3, figure=fig)
    fig.suptitle(f"{label} vs Target — Mean over all timesteps", fontsize=14)

    # Row 0: maps with coastlines
    map_panel(add_map_axes(fig, gs[0, 0]), mean_tgt_map, "Target ZWD [mm]", "Blues")
    map_panel(add_map_axes(fig, gs[0, 1]), mean_src_map, f"{label} [mm]", "Blues")
    map_panel(add_map_axes(fig, gs[0, 2]), mean_bias_map, "Bias (source - target) [mm]",
              "RdBu_r", vmax=symmetric_vmax(mean_bias_map), symmetric=True)
    map_panel(add_map_axes(fig, gs[1, 0]), rmse_map, "RMSE [mm]", "Reds")

    # Time series (regular axes)
    ax_ts = fig.add_subplot(gs[1, 1])
    bias_ts = diff.mean(dim=spatial_dims).values.ravel()
    ax_ts.bar(np.arange(len(bias_ts)), bias_ts, color="steelblue", alpha=0.7)
    ax_ts.axhline(0, color="k", lw=0.5)
    ax_ts.set_xlabel("Timestep index")
    ax_ts.set_ylabel("Bias [mm]")
    ax_ts.set_title("Spatial-mean Bias per timestep")

    # Scatter (regular axes)
    ax_sc = fig.add_subplot(gs[1, 2])
    tgt_v, src_v = subsample_scatter(zwd_tgt.values, zwd_src.values)
    ax_sc.scatter(tgt_v, src_v, s=0.5, alpha=0.1)
    lims = [min(tgt_v.min(), src_v.min()), max(tgt_v.max(), src_v.max())]
    ax_sc.plot(lims, lims, "r--", lw=1, label="1:1")
    ax_sc.set_xlabel("Target ZWD [mm]")
    ax_sc.set_ylabel(f"{label} [mm]")
    ax_sc.set_title("Scatter")
    ax_sc.legend()

    safe_label = label.lower().replace(" ", "_")
    fname = os.path.join(save_dir, f"zwd_{safe_label}_vs_target.png")
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


def plot_model_comparison(sources: dict, zwd_target: xr.DataArray, save_dir: str):
    """
    Combined plot comparing all sources against target.

    Layout:
      Row 0: bar chart | overlay scatter | RMSE difference map (with coastlines)
      Row 1: RMSE time series | bias time series
      Row 2: per-source mean bias maps (with coastlines)
    """
    labels = list(sources.keys())
    n_sources = len(labels)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"][:n_sources]

    # Precompute aligned diffs
    aligned = {}
    for label, zwd in sources.items():
        src_al, tgt_al = xr.align(zwd, zwd_target, join="inner")
        aligned[label] = {"src": src_al, "tgt": tgt_al, "diff": src_al - tgt_al}

    time_dims = [d for d in zwd_target.dims if d in ("init_time", "lead_time")]
    spatial_dims = [d for d in zwd_target.dims if d in ("latitude", "longitude")]

    # Overall stats per source
    stats = {}
    for label in labels:
        d = aligned[label]["diff"]
        stats[label] = {
            "bias": float(d.mean()),
            "rmse": float(np.sqrt((d ** 2).mean())),
        }

    n_cols = max(3, n_sources)
    fig = plt.figure(figsize=(6 * n_cols, 15), layout="constrained")
    gs = GridSpec(3, n_cols, figure=fig)
    fig.suptitle("Model Comparison — All sources vs Target ZWD", fontsize=14)

    # --- Row 0, Col 0: Bar chart of overall Bias & RMSE ---
    ax_bar = fig.add_subplot(gs[0, 0])
    x = np.arange(n_sources)
    width = 0.35
    biases = [stats[l]["bias"] for l in labels]
    rmses  = [stats[l]["rmse"] for l in labels]
    ax_bar.bar(x - width/2, biases, width, color=colors, alpha=0.7, label="Bias")
    ax_bar.bar(x + width/2, rmses,  width, color=colors, alpha=0.4,
               edgecolor=colors, linewidth=1.5, label="RMSE")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax_bar.axhline(0, color="k", lw=0.5)
    ax_bar.set_ylabel("[mm]")
    ax_bar.set_title("Overall Bias & RMSE")
    ax_bar.legend()

    # --- Row 0, Col 1: Overlay scatter ---
    ax_sc = fig.add_subplot(gs[0, 1])
    all_min, all_max = np.inf, -np.inf
    for i, label in enumerate(labels):
        tgt_v, src_v = subsample_scatter(
            aligned[label]["tgt"].values, aligned[label]["src"].values, max_pts=100_000)
        ax_sc.scatter(tgt_v, src_v, s=0.3, alpha=0.1, color=colors[i], label=label)
        all_min = min(all_min, tgt_v.min(), src_v.min())
        all_max = max(all_max, tgt_v.max(), src_v.max())
    ax_sc.plot([all_min, all_max], [all_min, all_max], "r--", lw=1, label="1:1")
    ax_sc.set_xlabel("Target ZWD [mm]")
    ax_sc.set_ylabel("Source ZWD [mm]")
    ax_sc.set_title("Scatter (all sources)")
    ax_sc.legend(markerscale=5, fontsize=8)

    # --- Row 0, Col 2: RMSE difference map with coastlines ---
    if n_sources >= 2:
        rmse_0 = np.sqrt((aligned[labels[0]]["diff"] ** 2).mean(dim=time_dims))
        rmse_1 = np.sqrt((aligned[labels[1]]["diff"] ** 2).mean(dim=time_dims))
        rmse_diff = rmse_1 - rmse_0  # positive = first source is better
        map_panel(add_map_axes(fig, gs[0, 2]), rmse_diff,
                  f"RMSE({labels[1]}) - RMSE({labels[0]}) [mm]\n(blue = {labels[0]} better)",
                  "RdBu_r", vmax=symmetric_vmax(rmse_diff), symmetric=True)

    # --- Row 1, Col 0: RMSE time series overlaid ---
    ax_ts = fig.add_subplot(gs[1, 0])
    for i, label in enumerate(labels):
        d = aligned[label]["diff"]
        rmse_ts = np.sqrt((d ** 2).mean(dim=spatial_dims)).values.ravel()
        ax_ts.plot(np.arange(len(rmse_ts)), rmse_ts, color=colors[i], lw=1.2,
                   label=label, alpha=0.8)
    ax_ts.set_xlabel("Timestep index")
    ax_ts.set_ylabel("RMSE [mm]")
    ax_ts.set_title("Spatial-mean RMSE per timestep")
    ax_ts.legend(fontsize=9)

    # --- Row 1, Col 1: Bias time series overlaid ---
    ax_bias_ts = fig.add_subplot(gs[1, 1])
    for i, label in enumerate(labels):
        d = aligned[label]["diff"]
        bias_ts = d.mean(dim=spatial_dims).values.ravel()
        ax_bias_ts.plot(np.arange(len(bias_ts)), bias_ts, color=colors[i], lw=1.2,
                        label=label, alpha=0.8)
    ax_bias_ts.axhline(0, color="k", lw=0.5)
    ax_bias_ts.set_xlabel("Timestep index")
    ax_bias_ts.set_ylabel("Bias [mm]")
    ax_bias_ts.set_title("Spatial-mean Bias per timestep")
    ax_bias_ts.legend(fontsize=9)

    # --- Row 2: Per-source mean bias maps with coastlines ---
    for i, label in enumerate(labels):
        if i >= n_cols:
            break
        mean_bias = aligned[label]["diff"].mean(dim=time_dims)
        map_panel(add_map_axes(fig, gs[2, i]), mean_bias, f"Mean Bias: {label} [mm]",
                  "RdBu_r", vmax=symmetric_vmax(mean_bias), symmetric=True)

    fname = os.path.join(save_dir, "zwd_model_comparison.png")
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


# ============================================================
# CLI
# ============================================================
def _subsample_times(da, every_n):
    """Keep every N-th init_time, matching what compute_zwd_integrated does."""
    if every_n <= 1:
        return da
    return da.isel(init_time=np.arange(0, da.sizes["init_time"], every_n))


def main():
    parser = argparse.ArgumentParser(
        description="Compare ZWD from Aurora models against target ground truth")
    parser.add_argument("--pred", required=True, help="Path to prediction zarr")
    parser.add_argument("--baseline", default=None,
                        help="Path to baseline zarr (no ZWD pred, integration only)")
    parser.add_argument("--target", required=True, help="Path to target zarr")
    parser.add_argument("--output", default=None, help="Save output dataset to zarr")
    parser.add_argument("--plot-dir", default="compare_zarrs_output", help="Directory to save plots")
    parser.add_argument("--every-n", type=int, default=1,
                        help="Use every N-th init_time step (default: all)")
    parser.add_argument("--static", default=None,
                        help="Path to static zarr/netcdf with geopotential_at_surface "
                             "(variable 'z' or 'geopotential_at_surface'). "
                             "Used to convert MSLP to actual surface pressure.")
    parser.add_argument("--no-plot", action="store_true", help="Skip plotting")
    args = parser.parse_args()

    os.makedirs(args.plot_dir, exist_ok=True)

    # ---- Load surface geopotential (optional but recommended) ----
    if args.static:
        print(f"\nLoading static data: {args.static}", flush=True)
        z_sfc = zio.load_surface_geopotential(args.static)
    else:
        z_sfc = None
        print("\nNote: No --static provided. MSLP will be used as surface pressure.")
        print("      For better accuracy over mountains, provide surface geopotential.")

    # ---- Load target and extract ground truth ZWD ----
    print(f"\n{'='*60}")
    print(f"Loading Target zarr: {args.target}", flush=True)
    target_ds = xr.open_zarr(args.target)
    print(f"  Variables : {list(target_ds.data_vars)}")
    print(f"  Dimensions: {dict(target_ds.sizes)}")

    _, has_zwd_t = check_structure(target_ds, label="Target")
    if not has_zwd_t:
        print("ERROR: Target zarr must contain zenith_wet_delay. Exiting.")
        return

    zwd_target = _subsample_times(target_ds["zenith_wet_delay"], args.every_n).compute()
    print(f"  Target ZWD: mean={float(zwd_target.mean()):.2f} mm, "
          f"range=[{float(zwd_target.min()):.1f}, {float(zwd_target.max()):.1f}] mm")

    # ---- Process prediction ----
    sources = {}

    print(f"\n{'='*60}")
    print(f"Loading Prediction zarr: {args.pred}", flush=True)
    pred_ds = xr.open_zarr(args.pred)
    print(f"  Variables : {list(pred_ds.data_vars)}")
    print(f"  Dimensions: {dict(pred_ds.sizes)}")

    ok_p, has_zwd_p = check_structure(pred_ds, label="Prediction")
    if not ok_p:
        print("ERROR: Prediction zarr missing required atmos variables. Exiting.")
        return

    sources["Finetuned integrated"] = compute_zwd_integrated(
        pred_ds, every_n=args.every_n, label="Finetuned integrated", z_sfc=z_sfc)

    if has_zwd_p:
        sources["Finetuned predicted"] = _subsample_times(
            pred_ds["zenith_wet_delay"], args.every_n).compute()

    pred_ds.close()

    # ---- Process baseline (optional) ----
    if args.baseline:
        print(f"\n{'='*60}")
        print(f"Loading Baseline zarr: {args.baseline}", flush=True)
        base_ds = xr.open_zarr(args.baseline)
        print(f"  Variables : {list(base_ds.data_vars)}")
        print(f"  Dimensions: {dict(base_ds.sizes)}")

        ok_b, _ = check_structure(base_ds, label="Baseline")
        if ok_b:
            sources["Baseline integrated"] = compute_zwd_integrated(
                base_ds, every_n=args.every_n, label="Baseline integrated", z_sfc=z_sfc)
        else:
            print("WARNING: Baseline missing required atmos variables. Skipping.")
        base_ds.close()

    target_ds.close()

    # ---- Statistics ----
    print_stats(sources, zwd_target)

    # ---- Plots ----
    if not args.no_plot:
        for label, zwd in sources.items():
            plot_per_source(label, zwd, zwd_target, save_dir=args.plot_dir)
        plot_model_comparison(sources, zwd_target, save_dir=args.plot_dir)

    # ---- Save output ----
    if args.output:
        ds_out = xr.Dataset({"zwd_target_mm": zwd_target})
        for label, zwd in sources.items():
            ds_out[f"zwd_{label.lower().replace(' ', '_')}_mm"] = zwd
        print(f"\nSaving to {args.output}...", flush=True)
        ds_out.to_zarr(args.output, mode="w")
        print("Done.")


if __name__ == "__main__":
    main()
