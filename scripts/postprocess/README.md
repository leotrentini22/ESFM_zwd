# ZWD postprocessing

Offline analysis of the ZWD (Zenith Wet Delay) predictions and of the physics
consistency loss. Every script runs in the `zarr_env` conda env via the shared
SLURM wrapper:

```bash
./launch.sh <script.py> [args...]        # submits, job name derived from the script
sbatch --time=02:00:00 launch.sh <script.py> [args...]   # override SLURM settings
```

## Scripts

| Script | Question it answers |
|---|---|
| `compare_zarrs.py` | How does a finetuned run's ZWD compare to the target — both the directly predicted head and the q/T-integrated field, optionally against a baseline run? |
| `compare_vs_external.py` | Does our integrator reproduce an independently produced ZWD product for a given day? (Sanity check of the integration itself.) |
| `reference_offset.py` | **Step 1.** What is `r = I(q_ERA5) − Z`, and is it an integration artifact (correlates with orography) or a genuine ERA5-q bias vs GNSS (correlates with humid regimes)? |
| `seasonal_offset.py` | **Step 1b.** Does `r` depend on time of year, on top of Step 1's latitude/elevation dependence — e.g. is the high-latitude residual that survives the k2' fix winter-driven or year-round? |
| `compare_models.py` | **Step 2c.** Across a no-physics baseline and its physics variants: how do predicted and integrated ZWD compare to ZWDX, how does `q` shift per level, and does `Δ zwd_int` correlate with `r`? |

Example invocations:

```bash
# Step 2c as actually run for the masked column (~7 min, 91 of 362 timestamps)
./launch.sh compare_models.py --every-n 4 --map-vmax 10 --bias-vmax 12 \
    --plot-dir step2c_masked_step10000_exant
# (defaults to nophys / phys_land / phys_land_detach at step 10000; supersedes the
#  earlier step2c_masked_step10000/, which predates the ex-Antarctica region)

# Same analysis on the Step-4 PRECIP arms: did the physics loss move q the same way
# there as in the zwd-only runs? Those zarrs carry q/t/msl/2t/zwd for exactly this.
P=/iopsstor/scratch/cscs/ltrentini/ESFM_outputs
./launch.sh compare_models.py --every-n 4 --map-vmax 10 --bias-vmax 12 \
    --plot-dir step4_precip_step10000 \
    --model nophys           $P/ESFM_s_nm_zwd_precip/predictions_test_set_subset_step10000.zarr \
    --model phys_land        $P/ESFM_s_nm_zwd_precip_phys/predictions_test_set_subset_step10000.zarr \
    --model phys_land_detach $P/ESFM_s_nm_zwd_precip_phys_detach/predictions_test_set_subset_step10000.zarr
# ETS on total_precipitation_MSWEP is NOT computed here -- it lives in the separate
# analysis repo. This script only answers the mechanism question.

# a finetuned run vs its target, with a baseline, subsampling init_times
./launch.sh compare_zarrs.py \
    --pred     .../checkpoints_esfm/zwd/lr_1e-4_lw_scheduler/pred_2020-07-25_600steps.zarr \
    --target   .../checkpoints_esfm/zwd/lr_1e-4_lw_scheduler/target_2020-07-25_600steps.zarr \
    --baseline .../checkpoints_esfm/zwd/lr_1e-4_lw_scheduler/pred_baseline_2020-07-25_600steps.zarr \
    --static static_vars.nc --every-n 50 --plot-dir zwd_large

./launch.sh compare_vs_external.py \
    --target target_2020-07-25_600steps.zarr \
    --external zwd_20200801.zarr --static static_vars.nc --date 2020-08-01

./launch.sh reference_offset.py --year 2018 --n-times 48
./launch.sh seasonal_offset.py --year 2018 --n-times-per-season 24
./launch.sh compare_models.py --limit-times 10        # smoke test

# the step-2c comparison as actually run (~7 min): fixed colour scales, explicit models
./launch.sh compare_models.py --every-n 4 --map-vmax 10 --bias-vmax 12 \
    --plot-dir step2c_every4_4models_vmax10 \
    --model nophys /iopsstor/.../ESFM_s_nm_zwd_13ep/predictions_test_set_subset_step5000.zarr \
    --model phys   /iopsstor/.../ESFM_s_nm_zwd_phys_13ep/predictions_test_set_subset_step5000.zarr
```

### `compare_models.py` figures

| File | Shows |
|---|---|
| `compare_models.png` | `Δzwd_int = I(q_model) − I(q_nophys)` maps + `Δ`-vs-`r` scatters — the **correction** each run applied |
| `compare_models_bias_vs_zwdx.png` | the **bias being corrected**: `r = I(q_ERA5) − ZWDX` plus every model's `I(q_model) − ZWDX`, one shared scale |
| `compare_models_bias_vs_zwdx_land.png` | the same panels masked to land, on the **same** scale as the global ones |
| `compare_models_delta_q_per_level.png` | `Δq` per pressure level (global mean — see the land/ocean caveat in `zwd_next_steps.md`) |

Colour scales are separate on purpose: `Δzwd_int` is a few mm while `r` is ~±25, so
one scale for both flattens whichever figure it isn't tuned for.

- `--map-vmax` fixes the `Δzwd_int` panels to ±VMAX (used: **10**) so the model columns
  are comparable to each other; panels whose robust range exceeds it are marked
  *(clipped)* in the title.
- `--bias-vmax` fixes the two bias figures (used: **12**). Both always share one scale
  across all their panels, and the land figure reuses the global figure's scale, so a
  masked panel can be read directly against its unmasked twin. The default (robust,
  covering every panel) lands near ±24, which is set by `r`'s tails and hides the
  mid-range differences between models.

The land-masked runs move **only** in the land figure — their global bias barely
changes because ocean is ~70 % of the area and carries no loss weight there.

### Read `land` next to `land_ex_antarctica`

Antarctica is land, so it enters every land-masked statistic and every land
correlation — and it is the single least trustworthy region in ZWDX. There
`r = I(q_ERA5) − ZWDX` averages **−12.2 mm**, rising to **−21.5 mm** on the >2500 m
plateau (where `I(q)` ≈ 3 mm against ZWDX ≈ 25 mm) and **−50 mm** in the worst cells.
Those tail cells therefore sit far out on the `r` axis, which is exactly the leverage
that sets a Pearson correlation.

> **Corrected 2026-08-22.** This section previously gave `r ≈ −35 mm` as the Antarctic
> value. That is the ~14th percentile of Antarctic land area, not the mean. Measured
> directly by `SwissClim_Evaluations/scripts/antarctic_r.py`, which reproduces this
> script's own `reference_offset_r_2020` regions bit-for-bit.

`--antarctica-lat` (default **−60**) adds a `land_ex_antarctica` region alongside
`land` in `vs_zwdx`, `reference_offset_r_2020` and `delta_zwd_int_vs_r`
(`corr_land_ex_antarctica`), and the scatter colours Antarctic land **orange** apart
from other land (brown). A model whose `corr_land` collapses once Antarctica is
dropped was fitting a ZWDX artifact, not the GNSS correction — the exact failure mode
the script's docstring warns about. Set `--antarctica-lat -90` to disable.

The wanted sign of the correlation is **negative**: `r > 0` means the integral is
wetter than ZWDX, so a correcting model has `Δzwd_int < 0` there.

`create_zarr_zwdx.py` lives in `scripts/prepare/` — it *builds* the ZWDX zarr from
the per-hour NetCDF files and runs upstream of everything here.

## Shared library (`zwdlib/`)

| Module | Contents |
|---|---|
| `physics.py` | Constants, `estimate_surface_pressure`, `compute_dp`, `compute_nwet_zwd`, `integrate_zwd` (single time), `compute_zwd_integrated` (whole dataset) |
| `regions.py` | `build_spatial_regions` (land/Antarctica/elevation-band masks), `lat_band_masks` — the single source of truth for the regions `reference_offset.py` and `seasonal_offset.py` both report |
| `stats.py` | `cos_weighted_mean` / `cos_weighted_rmse` / `spatial_corr` / `region_stats` / `error_stats` |
| `io.py` | WB2 + ZWDX default paths, `load_surface_geopotential`, `load_land_mask`, `hour_set`, `restrict_to_shared` |
| `plots.py` | `map_panel`, `add_map_axes`, `symmetric_vmax`, `subsample_scatter` |

All maps go through `plots.map_panel`, which block-averages fields with more than
360 latitudes. Downsampling by decimation (`[::2, ::2]`) aliases fine-scale
structure — notably the orography-driven banding in the offset fields — so
averaging is used everywhere.

**Refractivity constant.** Every `physics.py` function defaults to the reduced
`K2_PRIME` (~22.13 K/hPa), matching the training physics loss unconditionally since
2026-09-10 — see `utils/physics_constants.py`. Pass `k2=K2` explicitly only to
reproduce a *pre-2026-09-10* number; `reference_offset.py --also-legacy-k2` does
exactly that for the full region/season breakdown.

`zwdlib/physics.py` is the numpy/xarray twin of the torch integrator in
[`utils/physics_zwd.py`](../../utils/physics_zwd.py), which is what actually runs
inside the training physics loss. Two test files pin them together — Step-1 and
Step-2c conclusions are only meaningful if the offline integrator reproduces the
one the loss optimised:

- `tests/test_physics_zwd_parity.py` — the integration kernels agree over flat,
  mountainous and mixed orography.
- `tests/test_physics_zwd_loss.py` — the penalty term `physics_zwd_consistency`
  itself: the ZWD it integrates internally equals the offline integrator, its
  cos(lat) weighting equals `stats.cos_weighted_mean`, and `detach_zwd_pred`
  routes gradients as intended (the `phys` vs `phys_detach` distinction).

```bash
conda activate zarr_env && python -m pytest tests/
```

> **If Step 3 masks the physics loss to land**, note that the loss weights with
> `w = cos(lat)/mean(cos(lat))` then `nanmean`, while `stats.cos_weighted_mean`
> uses `sum(f·w)/sum(w)`. These agree exactly on dense fields (and ZWDX is dense —
> 0 % NaN), but diverge once the masked-out points are latitude-dependent, which is
> exactly what a land mask introduces. Mask by restricting the weights, not by
> writing NaNs into the residual, or the logged `zwd_bias_mm` will stop matching
> the offline numbers.

---

# ZWD integration formulas

What `zwdlib/physics.py` and `utils/physics_zwd.py` actually compute: a **direct
per-level wet-refractivity integration** in pressure coordinates. This avoids the
`Tm` approximation of the classical Askne–Nordius route (documented at the bottom
for reference) by evaluating the wet refractivity at every level.

## Constants (Bevis et al. 1994, consistent with NGL processing)

NGL quotes these in SI (K/Pa, K²/Pa); the table is in K/hPa, i.e. the NGL values
times 100, matching the `e_hpa` used by both integrators.

| Symbol | Value | Meaning |
|---|---|---|
| $g$ | $9.80665\ \text{m/s}^2$ | Standard gravity |
| $R_d$ | $287.05\ \text{J/(kg K)}$ | Specific gas constant, dry air |
| $k_1$ | $77.6\ \text{K/hPa}$ | Refractivity constant (enters only via $k_2'$) |
| $k_2$ | $70.4\ \text{K/hPa}$ | Refractivity constant |
| $k_3$ | $3.739 \times 10^{5}\ \text{K}^2/\text{hPa}$ | Refractivity constant |
| $L$ | $0.0065\ \text{K/m}$ | Standard temperature lapse rate |

## 1. Surface pressure from MSLP

Levels below ground must not contribute, so the actual surface pressure is
estimated from mean sea level pressure and the surface geopotential
$h = z_{sfc}/g$ via the hypsometric formula:

$$
p_s = \text{MSLP} \cdot \left(1 - \frac{L\,h}{T_0}\right)^{\frac{g}{R_d L}}
$$

with $T_0$ the 2 m temperature when available, else $288.15\ \text{K}$. Skipping
this step (using MSLP directly) overestimates ZWD over mountains.

## 2. Water vapour partial pressure

From specific humidity $q$ and pressure $p$:

$$
e = \frac{q \cdot p}{0.622 + 0.378 \cdot q}
$$

which inverts $q = \dfrac{0.622\, e}{p - 0.378\, e}$.

## 3. Pressure layer thickness (trapezoidal, surface-aware)

For $N$ levels $p_1 < p_2 < \dots < p_N$:

$$
\Delta p_k =
\begin{cases}
\tfrac{1}{2}(p_2 - p_1) & k = 1 \\[4pt]
\tfrac{1}{2}(p_{k+1} - p_{k-1}) & 1 < k < N \\[4pt]
\tfrac{1}{2}(p_N - p_{N-1}) & k = N
\end{cases}
$$

Underground levels are masked, $\Delta p_k = 0$ where $p_k > p_s$. The lowest
above-surface level $k^\*$ has its lower boundary clamped to $p_s$, recovering the
partial layer between the surface and the level above:

$$
\Delta p_{k^\*} = \min\left(p_s - \tfrac{1}{2}(p_{k^\*} + p_{k^\*-1}),\ 2\,\Delta p_{k^\*}\right)
$$

## 4. Wet refractivity and virtual temperature

Per level, with $e$ in hPa:

$$
N_{wet} = k_2 \frac{e}{T} + k_3 \frac{e}{T^2}, \qquad T_v = T\,(1 + 0.608\,q)
$$

## 5. Zenith Wet Delay

$$
\text{ZWD} = 10^{-6} \sum_{k} N_{wet,k} \cdot \frac{R_d\, T_{v,k}}{g\, p_k} \cdot \Delta p_k
\qquad [\text{m}]
$$

converted to millimetres by multiplying by $1000$.

## Pipeline summary

$$
(q, T, \text{MSLP}, z_{sfc}) \longrightarrow
\begin{cases}
p_s \ (\text{hypsometric}) \\
\Delta p_k \ (\text{underground mask}) \\
e_k = \dfrac{q_k p_k}{0.622 + 0.378 q_k}
\end{cases}
\longrightarrow
\begin{cases}
N_{wet,k} = k_2 \frac{e_k}{T_k} + k_3 \frac{e_k}{T_k^2} \\[6pt]
T_{v,k} = T_k (1 + 0.608 q_k)
\end{cases}
\longrightarrow \text{ZWD}
$$

## Error metrics

For each source $s$ against target $t$, cos(lat)-weighted to match the training
loss's latitude weighting:

$$
\text{Bias} = \overline{s - t}, \qquad
\text{RMSE} = \sqrt{\overline{(s-t)^2}}, \qquad
\text{Corr} = \frac{\text{cov}(s, t)}{\sigma_s\, \sigma_t}
$$

## Appendix: the classical $T_m$ / IWV route

Not used by this code, but the standard reference formulation. With
$k_2' = k_2 - k_1 \frac{M_w}{M_d} \approx 22.13\ \text{K/hPa}$ (the same $k_2'$ NGL
forms for its own ZWD→IWV step) and
$R_v = 461.5\ \text{J/(kg K)}$:

$$
\text{IWV} = \frac{1}{g}\sum_k q_k \Delta p_k, \qquad
T_m = \frac{\sum_k (e_k/T_k)\,\Delta p_k}{\sum_k (e_k/T_k^2)\,\Delta p_k}
$$

$$
\text{ZWD} = 10^{-8} \left(k_2' + \frac{k_3}{T_m}\right) R_v \cdot \text{IWV}
\qquad [\text{m}]
$$

## References

- **Rueger, J. M. (2002)**, *Refractive index formulae for radio waves*, FIG XXII International Congress. (Superseded here on 2026-09-01 — the code used Rueger's "best average" coefficients until then; NGL uses Bevis, so the labels do too.)
- **Nevada Geodetic Laboratory**, *ACN processing description*, geodesy.unr.edu/gps/ngl.acn.txt — the source for the coefficients actually used.
- **Askne, J. & Nordius, H. (1987)**, *Estimation of tropospheric delay for microwaves from surface weather data*, Radio Science, 22(3), 379–386.
- **Davis, J. L. et al. (1985)**, *Geodesy by radio interferometry: Effects of atmospheric modeling errors on estimates of baseline length*, Radio Science, 20(6), 1593–1607.
- **Bevis, M. et al. (1994)**, *GPS meteorology: Mapping zenith wet delays onto precipitable water*, J. Appl. Meteorol., 33(3), 379–386.
