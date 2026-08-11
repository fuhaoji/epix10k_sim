#!/usr/bin/env python3
"""
Merge per-shot PixelSim .h5 files into a single training-set file.

The output file is append-only and resizable, so you can run this after every
SLURM submission and keep growing one dataset:

    EdepMap   (N, 384, 352)  float32   keV per pixel        -> ML input
    EntryMap  (N, 384, 352)  uint16    primaries per pixel  -> ML target
    n_primaries, n_entries, seed        (N,)  int64
    total_edep_keV                      (N,)  float64
    label, source                       (N,)  str

    events/x0, y0            (M,) float32   continuous truth positions [mm]
    events/edep_total, edep_primary (M,) float32  [keV]
    events/shot_index        (M,) int64     row in EdepMap/EntryMap

Usage:
    python merge_shots.py --inputs outputs/shots --output outputs/epix_train.h5
    python merge_shots.py --inputs outputs/shots --output outputs/epix_train.h5 --delete
"""

import argparse
import glob
import os
import sys

import h5py
import numpy as np

STR = h5py.string_dtype(encoding="utf-8")


def _ensure_2d(f, name, shape_hw, dtype):
    if name in f:
        return f[name]
    h, w = shape_hw
    return f.create_dataset(
        name,
        shape=(0, h, w),
        maxshape=(None, h, w),
        dtype=dtype,
        chunks=(1, h, w),
        compression="gzip",
        compression_opts=4,
        shuffle=True,
    )


def _ensure_1d(f, name, dtype):
    if name in f:
        return f[name]
    return f.create_dataset(
        name,
        shape=(0,),
        maxshape=(None,),
        dtype=dtype,
        chunks=(1024,),
        compression="gzip" if dtype != STR else None,
    )


def _append(dset, values):
    n0 = dset.shape[0]
    k = len(values)
    dset.resize(n0 + k, axis=0)
    dset[n0:] = values
    return n0


def _attr(src, key, default=None):
    v = src.attrs.get(key, default)
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.ndarray):
        return v.item()
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True,
                    help="directory of per-shot .h5 files, or a glob pattern")
    ap.add_argument("--output", required=True, help="merged .h5 (created or appended)")
    ap.add_argument("--delete", action="store_true",
                    help="remove per-shot files after a successful merge")
    ap.add_argument("--no-events", action="store_true",
                    help="skip the per-event ground-truth arrays")
    args = ap.parse_args()

    pattern = args.inputs
    if os.path.isdir(pattern):
        pattern = os.path.join(pattern, "*.h5")
    files = sorted(glob.glob(pattern))
    files = [f for f in files if os.path.abspath(f) != os.path.abspath(args.output)]
    if not files:
        print(f"no input files matched {pattern}", file=sys.stderr)
        return 1

    merged, skipped = 0, []
    with h5py.File(args.output, "a") as out:
        edep = entry = None
        meta = {}

        for path in files:
            try:
                with h5py.File(path, "r") as fin:
                    e = fin["EdepMap"][...]
                    t = fin["EntryMap"][...]

                    if edep is None:
                        edep = _ensure_2d(out, "EdepMap", e.shape, "f4")
                        entry = _ensure_2d(out, "EntryMap", t.shape, "u2")
                        for k, dt in (("n_primaries", "i8"), ("n_entries", "i8"),
                                      ("seed", "i8"), ("total_edep_keV", "f8"),
                                      ("label", STR), ("source", STR)):
                            meta[k] = _ensure_1d(out, k, dt)
                        for k in ("pixel_pitch_x_um", "pixel_pitch_y_um",
                                  "beam_energy_MeV"):
                            if k not in out.attrs and k in fin.attrs:
                                out.attrs[k] = fin.attrs[k]
                        out.attrs["axes"] = "shot,y,x"
                        out.attrs["EdepMap_units"] = "keV"
                        out.attrs["EntryMap_units"] = "primary electrons"

                    if e.shape != edep.shape[1:]:
                        skipped.append((path, f"shape {e.shape}"))
                        continue

                    row = _append(edep, e[None, ...])
                    _append(entry, t[None, ...])
                    _append(meta["n_primaries"], [_attr(fin, "n_primaries", 0)])
                    _append(meta["n_entries"], [_attr(fin, "n_entries", 0)])
                    _append(meta["seed"], [_attr(fin, "seed", 0)])
                    _append(meta["total_edep_keV"], [_attr(fin, "total_edep_keV", 0.0)])
                    _append(meta["label"], [str(_attr(fin, "label", ""))])
                    _append(meta["source"], [os.path.basename(path)])

                    if not args.no_events and "events" in fin:
                        g = out.require_group("events")
                        n = fin["events/x0"].shape[0]
                        for k in ("x0", "y0", "edep_total", "edep_primary"):
                            if k in fin["events"]:
                                _append(_ensure_1d(g, k, "f4"), fin[f"events/{k}"][...])
                        _append(_ensure_1d(g, "shot_index", "i8"),
                                np.full(n, row, dtype="i8"))

                merged += 1
            except (OSError, KeyError) as exc:
                skipped.append((path, str(exc)))

        n_total = out["EdepMap"].shape[0] if "EdepMap" in out else 0

    print(f"merged {merged} shots -> {args.output} ({n_total} total)")
    for path, why in skipped:
        print(f"  skipped {path}: {why}", file=sys.stderr)

    if args.delete and merged:
        ok = {os.path.abspath(p) for p, _ in skipped}
        for path in files:
            if os.path.abspath(path) not in ok:
                os.remove(path)
        print(f"removed {merged} per-shot files")

    return 0


if __name__ == "__main__":
    sys.exit(main())