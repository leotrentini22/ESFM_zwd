"""Re-generate compare_models_delta_q_per_level.png with the land/ocean split.

The original plot in compare_models.py averaged Delta_q to a single *global* curve per
arm even though land_mean_kgkg / ocean_mean_kgkg were already sitting in
compare_models_stats.json -- global mixes the land-masked physics correction with the
unconstrained (and differently-signed near the surface) ocean response, which can flip
sign and read as if the correction goes the wrong way. See xai_paper_plan.md's Fig 3
gotcha for the incident this fixes. compare_models.py itself is fixed for future runs;
this script re-draws the existing step-10500 restab run from its already-computed JSON,
no zarr access needed.

Usage:
    python replot_delta_q_land_ocean.py [stats_json] [out_png]
    (defaults: restab_mechanism_step10500/{compare_models_stats.json,compare_models_delta_q_per_level.png})
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BASELINE_KEY = "nophys"
LEVELS_HPA = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]

stats_json = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "restab_mechanism_step10500" / "compare_models_stats.json"
out_png = Path(sys.argv[2]) if len(sys.argv) > 2 else stats_json.parent / "compare_models_delta_q_per_level.png"

stats = json.loads(stats_json.read_text())
other_keys = [k for k in stats["delta_q_per_level"] if not k.endswith("_flagged_levels")]

fig, (ax_land, ax_ocean) = plt.subplots(1, 2, figsize=(11, 5), sharey=True,
                                        layout="constrained")
for name in other_keys:
    line, = ax_land.plot(
        [stats["delta_q_per_level"][name][str(lev)]["land_mean_kgkg"] for lev in LEVELS_HPA],
        LEVELS_HPA, marker="o", label=f"{name} - {BASELINE_KEY}")
    ax_ocean.plot(
        [stats["delta_q_per_level"][name][str(lev)]["ocean_mean_kgkg"] for lev in LEVELS_HPA],
        LEVELS_HPA, marker="o", color=line.get_color(), label=f"{name} - {BASELINE_KEY}")
for ax, region in ((ax_land, "land"), (ax_ocean, "ocean")):
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("Delta_q (cos-lat weighted mean) [kg/kg]")
    ax.set_title(region)
# Once, not per-axes: with sharey=True the two axes share one y-axis, so inverting inside
# the loop above inverted it and then inverted it straight back, putting 1000 hPa at the
# top of the panel and the free troposphere at the bottom -- i.e. the atmosphere upside
# down, in a figure whose whole point is that the correction sits in the boundary layer.
ax_land.invert_yaxis()
ax_land.set_ylabel("pressure level [hPa]")
ax_land.legend(fontsize=8)
fig.suptitle("Delta_q per level, land vs ocean (the physics loss is land-masked)")
fig.supxlabel("Note: land and ocean panels use different x-axis scales — ocean is roughly an order of "
              "magnitude smaller, not flat.", fontsize=9, color="0.35")
fig.savefig(out_png, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"wrote {out_png}")
