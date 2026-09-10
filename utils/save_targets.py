# Copyright (c) 2026 ETH Zurich
# Authors: see CONTRIBUTORS.md
# Licensed under the MIT License. See the LICENSE file in the repository root.

"""Write the ground truth matching a prediction zarr, sampled at ``valid_time``.

Motivation
----------
The prediction stores are scored by SwissClim_Evaluations, which otherwise has to
assemble the ground truth itself by lazily merging the three source stores with
``xr.combine_by_coords(join="outer")`` and rechunking. The stores have mutually
incompatible chunk geometry, so that merge is a many-to-many rechunk that kills the
evaluator's dask workers:

* WeatherBench2 ``specific_humidity`` -- ``[552264, 37, 721, 1440]`` in chunks of
  ``[1, 37, 721, 1440]``, i.e. 146 MiB per chunk with all 37 levels in one chunk.
* ZWDX ``zenith_wet_delay`` -- ``[131496, 721, 1440]`` in chunks of ``[1, 720, 1440]``
  (an irregular latitude split, because the store is 721 wide).
* MSWEP ``total_precipitation_MSWEP`` -- ``[32625, 720, 1440]`` in chunks of
  ``[30, 90, 180]``; 64 input chunks per ``[1, 720, 1440]`` output chunk.

The inference pipeline already knows which init_times, lead times, levels, grid and
source stores a run used, so it can emit the aligned ground truth at write time for
free. This module does that, and removes the whole problem class.

Design notes
------------
The target is derived from the *prediction store*, not re-derived from the config: the
variable list, valid times, grid and levels are all read back off the finished
prediction zarr, and the dataset config is consulted only to answer "which store does
this variable come from". That makes "coordinates are element-wise identical" true by
construction rather than by coincidence, and it automatically tracks
``--save_surf_vars`` / ``--save_atmos_vars`` and any level subsetting.

**Units.** Nothing is transformed here. ``esfm/model/esfm.py`` calls
``preds.unnormalise(...)`` on every non-training forward, so the values in the
prediction zarr are already in the raw units of the source stores -- including
``total_precipitation_MSWEP``, whose ``log(1 + x/1e-5)`` transform is part of
normalisation (:mod:`esfm.normalisation`) and is therefore inverted on the way out.
The saved prediction name is ``output_surf_var_name(k)``, which strips the ``_log``
suffix for exactly that reason. Copying the source values verbatim is what puts target
and prediction in the same space; applying any transform here would break it.

**Accumulation windows.** MSWEP is a 6 h accumulation sampled 3-hourly, but no window
reasoning is applied or needed: ``utils/dataset.py::_get_forecast`` looks the target
timestamp ``y_t = x_t1 + lead_time`` up in each extended store's *own* time index with
no offset, so the model was trained against the row the store labels with the valid
time. This module resolves the same label the same way. If that convention is ever
wrong it is wrong identically for training, prediction and target, which is the only
property that matters for scoring.

**Memory.** The store is built by streaming: a metadata-only template is written first,
then one timestep (or a small batch) is read and written per iteration with ``region=``.
No lazy graph spans the whole time axis. Reading WB2 ``specific_humidity`` costs one
146 MiB chunk per timestep regardless -- the level axis is a single chunk -- but only a
couple are alive at a time, so peak RSS stays in the low hundreds of MiB.
"""

import argparse
import logging
import os
from typing import Optional, Union

import numpy as np
import pandas as pd
import xarray as xr
import yaml
import zarr
from packaging import version

from utils.var_names import (
    d_atmos_abr2full,
    d_srf_abr2full,
    output_surf_var_name,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# zarr 3.0 moved the compressor API out to numcodecs. Mirrors the check in
# utils/merge_predictions.py so both writers behave the same on either version.
ZARR_VERSION = version.parse(zarr.__version__)
USE_NUMCODECS = ZARR_VERSION >= version.parse("3.0.0")

# Chunking the evaluator's policy wants: one chunk per read task, no rechunking.
# time=1, level=1, full spatial field -> 720 * 1440 * 4 B = 3.96 MiB.
TARGET_SPATIAL_CHUNK = (720, 1440)

# Coordinate variables of the prediction store, i.e. everything that is not a
# predicted field.
_PRED_COORD_KEYS = ('init_time', 'lead_time', 'latitude', 'longitude', 'level', 'ensemble')


def get_blosc_compressor(cname: str = 'lz4', clevel: int = 5):
    """Blosc/lz4 compressor, matching what the source stores use."""
    if USE_NUMCODECS:
        import numcodecs
        return numcodecs.Blosc(cname=cname, clevel=clevel, shuffle=numcodecs.Blosc.SHUFFLE)
    return zarr.Blosc(cname=cname, clevel=clevel, shuffle=zarr.Blosc.SHUFFLE)


def _du_bytes(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total


def _human(n_bytes: float) -> str:
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if abs(n_bytes) < 1024.0:
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024.0
    return f"{n_bytes:.1f} PiB"


def resolve_source_stores(
    dataset_config_path: str,
    data_source: str,
    data_path_prefix: Optional[str] = None,
) -> dict:
    """Map each predicted variable name to the store and variable it comes from.

    Returns ``{output_name: {'store': path, 'variable': name, 'kind': 'surf'|'atmos'}}``
    covering every surface and atmospheric variable the ``data_source`` entry declares,
    whether or not the run actually saved it -- the caller intersects with the
    prediction store's ``data_vars``.

    The output name and the source variable name are always identical. For plain
    variables that is ``d_srf_abr2full[k]`` / ``d_atmos_abr2full[k]``; for the
    ``LOG_TRANSFORM_VARS`` both ``output_surf_var_name`` (predictions, post-unnormalise)
    and ``utils/dataset.py`` (reading the raw source) strip the ``_log`` suffix, so they
    agree. See the module docstring.
    """
    if data_path_prefix is None:
        data_path_prefix = os.getenv("ESFM_DATA_PATH_PREFIX", "/capstor/store/cscs/")
    data_path_prefix = data_path_prefix.rstrip("/") + "/"

    with open(dataset_config_path, 'r') as fh:
        cfg = yaml.safe_load(fh)
    if data_source not in cfg:
        raise KeyError(
            f"Data source '{data_source}' not found in {dataset_config_path}. "
            f"Available: {sorted(cfg)}"
        )
    conf = cfg[data_source]['conf']

    main_path = conf['path']
    if isinstance(main_path, list):
        # WeatherBench2Multi splits the record over several stores, so a single time
        # index no longer identifies a row. Supporting it means concatenating time
        # axes; nothing that currently writes ZWD/precip targets needs it.
        raise NotImplementedError(
            f"Data source '{data_source}' has a list-valued 'path' ({main_path}); "
            f"target saving currently supports single-store sources only."
        )
    main_path = os.path.join(data_path_prefix, main_path)

    extended_vars = conf.get('extended_vars') or []
    extended_path = conf.get('extended_path') or {}

    def _store_for(short_name: str) -> str:
        if short_name in extended_vars:
            # extended_path values are absolute; join is a no-op for those and still
            # correct if a relative path is ever used.
            return os.path.join(data_path_prefix, extended_path[short_name])
        return main_path

    sources = {}
    for k in conf.get('surf_vars') or []:
        if k == 'co2':
            # Derived from a CSV by ScalarCO2Mapper, not read from a store.
            continue
        if k not in d_srf_abr2full:
            continue
        name = output_surf_var_name(k)
        sources[name] = {'store': _store_for(k), 'variable': name, 'kind': 'surf'}
    for k in conf.get('atmos_vars') or []:
        if k not in d_atmos_abr2full:
            continue
        name = d_atmos_abr2full[k]
        sources[name] = {'store': _store_for(k), 'variable': name, 'kind': 'atmos'}
    return sources


def _axis_selector(src_values: np.ndarray, want_values: np.ndarray, axis_name: str,
                   store: str) -> Union[slice, np.ndarray]:
    """Positional selector picking ``want_values`` out of ``src_values``.

    Returns a ``slice`` when the wanted values are a contiguous ascending run (the
    common case: latitude is the first 720 of 721, longitude is all 1440), otherwise an
    integer index array. Raises if anything is missing, rather than silently reindexing
    to NaN -- a grid mismatch here is a bug, not a data gap.
    """
    idx = pd.Index(src_values).get_indexer(want_values)
    missing = np.flatnonzero(idx < 0)
    if missing.size:
        raise ValueError(
            f"{store}: {missing.size} requested {axis_name} value(s) absent from the "
            f"source store, e.g. {want_values[missing[:5]].tolist()}. The target grid "
            f"must be a subset of the source grid."
        )
    if idx.size > 1 and np.all(np.diff(idx) == 1):
        return slice(int(idx[0]), int(idx[-1]) + 1)
    if idx.size == 1:
        return slice(int(idx[0]), int(idx[0]) + 1)
    return idx


class _RunningStats:
    """Streaming min/max/mean/NaN-fraction, so validation costs no extra reads."""

    def __init__(self):
        self.count = 0
        self.nan_count = 0
        self.total = 0.0
        self.vmin = np.inf
        self.vmax = -np.inf

    def update(self, arr: np.ndarray):
        finite = np.isfinite(arr)
        n_finite = int(finite.sum())
        self.count += arr.size
        self.nan_count += arr.size - n_finite
        if n_finite:
            vals = arr[finite]
            self.total += float(vals.sum(dtype=np.float64))
            self.vmin = min(self.vmin, float(vals.min()))
            self.vmax = max(self.vmax, float(vals.max()))

    @property
    def mean(self) -> float:
        n_finite = self.count - self.nan_count
        return self.total / n_finite if n_finite else float('nan')

    @property
    def nan_fraction(self) -> float:
        return self.nan_count / self.count if self.count else float('nan')


def write_target_store(
    prediction_path: str,
    dataset_config_path: str,
    data_source: str,
    target_path: Optional[str] = None,
    data_path_prefix: Optional[str] = None,
    batch_size: int = 1,
    overwrite: bool = True,
    pred_stats_samples: int = 8,
) -> str:
    """Write the ground truth matching ``prediction_path`` and validate it.

    Args:
        prediction_path: Finished prediction zarr to mirror.
        dataset_config_path: ``dataset_config.yaml``, used only to locate source stores.
        data_source: Key in that config, e.g. ``era5_zwd_precip``.
        target_path: Output store. Defaults to ``prediction_path`` with the leading
            ``predictions`` of the basename replaced by ``targets``.
        batch_size: Timesteps read and written per iteration. 1 keeps peak RSS lowest.
        overwrite: Replace an existing target store. When False, an existing store is
            an error.
        pred_stats_samples: Timesteps of the *prediction* store to sample for the
            magnitude cross-check. The full store is tens of GB, so this is a
            subsample; 0 disables the cross-check.

    Returns:
        Path to the written store.
    """
    if target_path is None:
        parent, base = os.path.split(prediction_path.rstrip('/'))
        stem, ext = os.path.splitext(base)
        # '_sharded' describes the prediction store's rewritten chunk layout; the target
        # is written with its own chunking, so the suffix would misdescribe it.
        if stem.endswith('_sharded'):
            stem = stem[: -len('_sharded')]
        if stem.startswith('predictions'):
            stem = 'targets' + stem[len('predictions'):]
        else:
            stem = 'targets_' + stem
        target_path = os.path.join(parent, stem + ext)

    if os.path.exists(target_path):
        if not overwrite:
            raise FileExistsError(f"Target store already exists: {target_path}")
        logging.info(f"Removing existing target store {target_path}")
        import shutil
        shutil.rmtree(target_path)

    logging.info(f"Building ground truth for {prediction_path}")
    pred = xr.open_zarr(prediction_path)

    # ---- 1. what the run predicted -------------------------------------------------
    init_times = pred.init_time.values.astype('datetime64[ns]')
    lead_times = pred.lead_time.values
    # valid_time = init_time + lead_time, deduplicated across lead times (a rollout run
    # revisits the same valid_time from several inits/leads). np.unique sorts ascending;
    # for the single-lead case that is exactly the prediction order, which is already
    # ascending and unique.
    valid_times = np.unique((init_times[:, None] + lead_times[None, :]).ravel())
    valid_times = valid_times.astype('datetime64[ns]')
    n_time = valid_times.size
    logging.info(
        f"{init_times.size} init_time x {lead_times.size} lead_time "
        f"-> {n_time} unique valid_time ({valid_times[0]} .. {valid_times[-1]})"
    )

    pred_lat = pred.latitude.values
    pred_lon = pred.longitude.values
    pred_levels = pred.level.values if 'level' in pred.coords else np.array([], dtype='int64')
    pred_vars = [v for v in pred.data_vars if v not in _PRED_COORD_KEYS]
    logging.info(f"Prediction variables: {pred_vars}")
    logging.info(
        f"Grid: latitude {pred_lat.size} ({pred_lat[0]} .. {pred_lat[-1]}), "
        f"longitude {pred_lon.size} ({pred_lon[0]} .. {pred_lon[-1]}), "
        f"levels {pred_levels.tolist()}"
    )

    # ---- 2. resolve sources --------------------------------------------------------
    sources = resolve_source_stores(dataset_config_path, data_source, data_path_prefix)
    unknown = [v for v in pred_vars if v not in sources]
    if unknown:
        raise KeyError(
            f"No source store for predicted variable(s) {unknown} in data source "
            f"'{data_source}' of {dataset_config_path}. Known: {sorted(sources)}"
        )
    plan = {v: sources[v] for v in pred_vars}
    for name, spec in plan.items():
        logging.info(f"  {name:<28} <- {spec['store']}::{spec['variable']}")

    # Open each distinct store once, without dask: xarray's lazy backend indexing means
    # nothing is read until .values, and no graph is built over the time axis.
    store_paths = sorted({spec['store'] for spec in plan.values()})
    stores = {p: xr.open_zarr(p, chunks=None) for p in store_paths}

    # ---- 3. per-variable positional selectors --------------------------------------
    readers = {}
    for name, spec in plan.items():
        ds = stores[spec['store']]
        if spec['variable'] not in ds.data_vars:
            raise KeyError(
                f"Variable '{spec['variable']}' not found in {spec['store']}. "
                f"Available: {sorted(ds.data_vars)[:20]}"
            )
        da = ds[spec['variable']]
        sel = {
            'latitude': _axis_selector(ds.latitude.values, pred_lat, 'latitude', spec['store']),
            'longitude': _axis_selector(ds.longitude.values, pred_lon, 'longitude', spec['store']),
        }
        if spec['kind'] == 'atmos':
            sel['level'] = _axis_selector(ds.level.values, pred_levels, 'level', spec['store'])

        # Resolve every valid_time against this store's own time index, with no offset
        # -- the same label lookup utils/dataset.py does when it builds training pairs.
        pos = pd.Index(ds.time.values.astype('datetime64[ns]')).get_indexer(valid_times)
        missing = np.flatnonzero(pos < 0)
        if missing.size:
            sample = np.datetime_as_string(valid_times[missing[:5]], unit='h').tolist()
            raise KeyError(
                f"{spec['store']}::{spec['variable']} is missing {missing.size} of "
                f"{n_time} valid_time(s), e.g. {sample}. The dataset only builds "
                f"forecast pairs on timestamps common to every store, so a gap here "
                f"means the target is not the field the model was scored against."
            )
        readers[name] = {'da': da, 'sel': sel, 'pos': pos, 'kind': spec['kind'],
                         'attrs': dict(da.attrs), 'spec': spec}

    # ---- 4. metadata-only template -------------------------------------------------
    import dask.array as dka

    coords = {
        'time': valid_times,
        'latitude': pred_lat,
        'longitude': pred_lon,
    }
    if pred_levels.size:
        coords['level'] = pred_levels

    template_vars = {}
    encoding = {}
    for name, r in readers.items():
        if r['kind'] == 'atmos':
            dims = ('time', 'level', 'latitude', 'longitude')
            shape = (n_time, pred_levels.size) + TARGET_SPATIAL_CHUNK
            chunks = (1, 1) + TARGET_SPATIAL_CHUNK
        else:
            dims = ('time', 'latitude', 'longitude')
            shape = (n_time,) + TARGET_SPATIAL_CHUNK
            chunks = (1,) + TARGET_SPATIAL_CHUNK
        shape = shape[:-2] + (pred_lat.size, pred_lon.size)
        chunks = chunks[:-2] + (pred_lat.size, pred_lon.size)
        attrs = dict(r['attrs'])
        attrs.setdefault('source_store', r['spec']['store'])
        attrs.setdefault('source_variable', r['spec']['variable'])
        template_vars[name] = xr.DataArray(
            dka.full(shape, np.nan, chunks=chunks, dtype='float32'),
            dims=dims, attrs=attrs,
        )
        encoding[name] = {
            'chunks': chunks,
            'compressor': get_blosc_compressor(),
            'dtype': 'float32',
            '_FillValue': np.nan,
        }

    template = xr.Dataset(template_vars, coords=coords)
    template.attrs = {
        'title': 'Ground truth aligned to ESFM predictions',
        'created_by': 'utils/save_targets.py',
        'prediction_store': prediction_path,
        'dataset_config': os.path.abspath(dataset_config_path),
        'data_source': data_source,
        'note': (
            'Values are verbatim from the source stores, in the same units and '
            'normalisation state as the prediction store (predictions are written '
            'after Batch.unnormalise, which also inverts the MSWEP log transform). '
            'time is the forecast valid_time = init_time + lead_time.'
        ),
    }

    logging.info(f"Writing template metadata to {target_path}")
    try:
        template.to_zarr(target_path, mode='w', encoding=encoding, compute=False,
                         consolidated=True, zarr_format=2)
    except TypeError:
        template.to_zarr(target_path, mode='w', encoding=encoding, compute=False,
                         consolidated=True)

    # ---- 5. stream ----------------------------------------------------------------
    stats = {name: _RunningStats() for name in readers}
    batch_size = max(1, int(batch_size))
    for start in range(0, n_time, batch_size):
        stop = min(start + batch_size, n_time)
        block = {}
        for name, r in readers.items():
            frames = []
            for i in range(start, stop):
                sel = dict(r['sel'])
                sel['time'] = int(r['pos'][i])
                arr = np.asarray(r['da'].isel(**sel).values, dtype='float32')
                stats[name].update(arr)
                frames.append(arr)
            data = np.stack(frames, axis=0)
            dims = (('time', 'level', 'latitude', 'longitude') if r['kind'] == 'atmos'
                    else ('time', 'latitude', 'longitude'))
            block[name] = xr.DataArray(data, dims=dims)
            del frames, data
        # Coordinates are already on disk from the template; a region write must carry
        # data variables only.
        xr.Dataset(block).to_zarr(target_path, region={'time': slice(start, stop)})
        del block
        if (start // batch_size) % 25 == 0 or stop == n_time:
            logging.info(f"  wrote timesteps {start}-{stop - 1} of {n_time}")

    try:
        zarr.consolidate_metadata(target_path)
    except Exception as exc:  # pragma: no cover - metadata already written by template
        logging.warning(f"Could not re-consolidate metadata: {exc}")

    logging.info(f"Ground truth written to {target_path}")

    _validate_target_store(target_path, prediction_path, pred, valid_times, pred_lat,
                           pred_lon, pred_levels, readers, stats, pred_stats_samples)
    return target_path


def _validate_target_store(target_path, prediction_path, pred, valid_times, pred_lat,
                           pred_lon, pred_levels, readers, stats, pred_stats_samples):
    """Verify and report; raises on the checks that indicate a broken store."""
    tgt = xr.open_zarr(target_path)
    failures = []

    print()
    print("=" * 78)
    print(f"TARGET STORE VALIDATION  {target_path}")
    print("=" * 78)

    # 1. every prediction valid_time is covered
    init_times = pred.init_time.values.astype('datetime64[ns]')
    wanted = np.unique((init_times[:, None] + pred.lead_time.values[None, :]).ravel())
    have = tgt.time.values.astype('datetime64[ns]')
    missing = np.setdiff1d(wanted.astype('datetime64[ns]'), have)
    print(f"\n[1] valid_time coverage: {have.size} target times, "
          f"{wanted.size} distinct prediction valid_times")
    if missing.size:
        sample = np.datetime_as_string(missing[:5], unit='h').tolist()
        print(f"    FAIL: {missing.size} prediction valid_time(s) absent, e.g. {sample}")
        failures.append(f"{missing.size} valid_times missing from the target store")
    else:
        print(f"    OK: all covered, {have[0]} .. {have[-1]}")
    if have.size > 1 and not np.all(np.diff(have) > np.timedelta64(0)):
        print("    FAIL: target time axis is not strictly increasing")
        failures.append("target time axis not strictly increasing")

    # 2. coordinates element-wise identical to the prediction store
    print("\n[2] coordinate identity vs prediction store")
    for cname, pvals in (('latitude', pred_lat), ('longitude', pred_lon),
                         ('level', pred_levels)):
        if cname == 'level' and not pred_levels.size:
            continue
        tvals = tgt[cname].values
        same = tvals.shape == pvals.shape and np.array_equal(tvals, pvals)
        print(f"    {cname:<10} n={tvals.size:<6} identical={same}"
              f"  ({tvals[0]} .. {tvals[-1]})")
        if not same:
            failures.append(f"{cname} coordinate differs from the prediction store")

    # 3/4. NaN fraction and magnitudes, accumulated during the write (no extra reads)
    print("\n[3+4] per-variable NaN fraction and magnitude (target, full store)")
    print(f"    {'variable':<28} {'NaN frac':>10} {'min':>13} {'max':>13} {'mean':>13}")
    for name, st in stats.items():
        print(f"    {name:<28} {st.nan_fraction:>10.6f} {st.vmin:>13.5g} "
              f"{st.vmax:>13.5g} {st.mean:>13.5g}")

    if pred_stats_samples:
        n_init = pred.init_time.size
        k = int(min(pred_stats_samples, n_init))
        idx = np.unique(np.linspace(0, n_init - 1, k).astype(int))
        print(f"\n    prediction store, same statistics over a {idx.size}-init_time "
              f"subsample (full store is too large to scan):")
        print(f"    {'variable':<28} {'NaN frac':>10} {'min':>13} {'max':>13} {'mean':>13}")
        for name in stats:
            try:
                sub = pred[name].isel(init_time=idx).values
            except Exception as exc:
                print(f"    {name:<28} unreadable: {exc}")
                continue
            finite = np.isfinite(sub)
            nfrac = 1.0 - finite.mean()
            if finite.any():
                vals = sub[finite]
                print(f"    {name:<28} {nfrac:>10.6f} {vals.min():>13.5g} "
                      f"{vals.max():>13.5g} {vals.mean():>13.5g}")
            else:
                print(f"    {name:<28} {nfrac:>10.6f} {'all-NaN':>13}")
            del sub
        print("    (an order-of-magnitude mismatch here means a units or "
              "normalisation bug)")

    # 5. size and on-disk chunk shape
    print("\n[5] on-disk layout")
    total = _du_bytes(target_path)
    zg = zarr.open_group(target_path, mode='r')
    for name in stats:
        arr = zg[name]
        print(f"    {name:<28} shape={tuple(arr.shape)} chunks={tuple(arr.chunks)} "
              f"dtype={arr.dtype}")
    print(f"    total store size: {_human(total)}")

    print()
    if failures:
        print("VALIDATION FAILED:")
        for f in failures:
            print(f"  - {f}")
        print("=" * 78)
        raise ValueError(
            f"Target store {target_path} failed validation: {'; '.join(failures)}"
        )
    print("VALIDATION PASSED")
    print("=" * 78)
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Write the ground truth zarr matching an existing prediction zarr.",
    )
    parser.add_argument("prediction_path", help="Path to the prediction zarr store.")
    parser.add_argument(
        "--dataset_config_path", default="dataset_config.yaml",
        help="Dataset config used to locate the source stores. [default: dataset_config.yaml]",
    )
    parser.add_argument(
        "--data_source", required=True,
        help="Key in the dataset config the run used, e.g. era5_zwd_precip.",
    )
    parser.add_argument(
        "--target_path", default=None,
        help="Output store. Default: sibling of the prediction store with "
             "'predictions' replaced by 'targets'.",
    )
    parser.add_argument(
        "--batch_size", type=int, default=1,
        help="Timesteps per read/write iteration. [default: 1]",
    )
    parser.add_argument(
        "--pred_stats_samples", type=int, default=8,
        help="init_times of the prediction store to sample for the magnitude "
             "cross-check; 0 disables it. [default: 8]",
    )
    parser.add_argument(
        "--no-overwrite", dest="overwrite", action="store_false",
        help="Fail instead of replacing an existing target store.",
    )
    args = parser.parse_args()

    write_target_store(
        prediction_path=args.prediction_path,
        dataset_config_path=args.dataset_config_path,
        data_source=args.data_source,
        target_path=args.target_path,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
        pred_stats_samples=args.pred_stats_samples,
    )


if __name__ == "__main__":
    main()
