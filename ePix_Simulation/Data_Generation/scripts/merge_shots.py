#!/usr/bin/env python3
"""
Present all per-config .h5 files as one file.

Two modes:

  --mode vds   (default)  Build an HDF5 Virtual Dataset. Instant, zero extra
                          bytes, reads exactly like a real concatenated file.
                          The per-config files must stay where they are; do
                          NOT delete them.

  --mode copy             Physically concatenate into one self-contained file.
                          Costs a full second copy of the dataset and hours of
                          I/O at 10^5 shots. Use only if the output has to
                          leave the filesystem as a single artefact.

Both modes verify every source file and skip (with a warning) any that is
corrupt or has mismatched geometry.

Usage
-----
    python3 merge_shots.py --inputs ../outputs/shots \
                           --output ../outputs/epix_training_data.h5
"""

import argparse
import glob
import os
import sys

import h5py
import numpy as np

STACKS = {"EdepMap": "f4", "EntryMap": "u2"}
COLUMNS = {"num_electrons": "i4",
           "beam_energy_MeV": "f4",
           "detector_thickness_um": "f4"}
ALL_KEYS = list(STACKS) + list(COLUMNS)


def inspect(paths):
    """Return (usable_sources, ny, nx, total_rows)."""
    usable, ny, nx, total = [], None, None, 0
    for p in paths:
        try:
            with h5py.File(p, "r") as f:
                missing = [k for k in ALL_KEYS if k not in f]
                if missing:
                    print(f"[skip] {os.path.basename(p)}: missing {missing}",
                          file=sys.stderr)
                    continue
                n = min(int(f[k].shape[0]) for k in ALL_KEYS)
                if n == 0:
                    print(f"[skip] {os.path.basename(p)}: no rows",
                          file=sys.stderr)
                    continue
                fny, fnx = f["EdepMap"].shape[1:3]
                if ny is None:
                    ny, nx = int(fny), int(fnx)
                elif (int(fny), int(fnx)) != (ny, nx):
                    print(f"[skip] {os.path.basename(p)}: geometry "
                          f"{fny}x{fnx} != {ny}x{nx}", file=sys.stderr)
                    continue
        except Exception as e:
            print(f"[skip] {os.path.basename(p)}: unreadable ({e})",
                  file=sys.stderr)
            continue
        usable.append((p, n))
        total += n
    return usable, ny, nx, total


def build_vds(sources, ny, nx, out_path):
    layouts = {}
    for name, dt in STACKS.items():
        layouts[name] = h5py.VirtualLayout(
            shape=(sum(n for _, n in sources), ny, nx), dtype=np.dtype(dt))
    for name, dt in COLUMNS.items():
        layouts[name] = h5py.VirtualLayout(
            shape=(sum(n for _, n in sources),), dtype=np.dtype(dt))

    offset = 0
    for path, n in sources:
        rel = os.path.relpath(path, os.path.dirname(os.path.abspath(out_path)))
        for name in STACKS:
            src = h5py.VirtualSource(rel, name, shape=(n, ny, nx))
            layouts[name][offset:offset + n, :, :] = src
        for name in COLUMNS:
            src = h5py.VirtualSource(rel, name, shape=(n,))
            layouts[name][offset:offset + n] = src
        offset += n

    with h5py.File(out_path, "w") as f:
        for name, layout in layouts.items():
            f.create_virtual_dataset(name, layout)
        f.attrs["ny"], f.attrs["nx"] = ny, nx
        f.attrs["n_source_files"] = len(sources)
        f.attrs["layout"] = "virtual"
    return offset


def build_copy(sources, ny, nx, out_path, chunk_rows=64):
    total = sum(n for _, n in sources)
    with h5py.File(out_path, "w") as out:
        dsets = {}
        for name, dt in STACKS.items():
            dsets[name] = out.create_dataset(
                name, shape=(total, ny, nx), dtype=dt,
                chunks=(1, ny, nx), compression="gzip", compression_opts=4,
                shuffle=True)
        for name, dt in COLUMNS.items():
            dsets[name] = out.create_dataset(name, shape=(total,), dtype=dt)

        offset = 0
        for i, (path, n) in enumerate(sources, 1):
            with h5py.File(path, "r") as src:
                for start in range(0, n, chunk_rows):
                    stop = min(start + chunk_rows, n)
                    for name in ALL_KEYS:
                        dsets[name][offset + start:offset + stop] = \
                            src[name][start:stop]
            offset += n
            if i % 25 == 0 or i == len(sources):
                print(f"  {i}/{len(sources)} files, {offset:,}/{total:,} rows")

        out.attrs["ny"], out.attrs["nx"] = ny, nx
        out.attrs["n_source_files"] = len(sources)
        out.attrs["layout"] = "copy"
    return total


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", required=True,
                   help="directory of per-config .h5 files (or a glob)")
    p.add_argument("--output", required=True)
    p.add_argument("--mode", choices=["vds", "copy"], default="vds")
    args = p.parse_args()

    pattern = (os.path.join(args.inputs, "*.h5")
               if os.path.isdir(args.inputs) else args.inputs)
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise SystemExit(f"no .h5 files matched {pattern}")

    print(f"inspecting {len(paths)} file(s)...")
    sources, ny, nx, total = inspect(paths)
    if not sources:
        raise SystemExit("no usable source files")

    print(f"usable: {len(sources)} file(s), {total:,} shots, "
          f"{ny}x{nx} pixels")

    if args.mode == "vds":
        n = build_vds(sources, ny, nx, args.output)
        print(f"wrote virtual dataset {args.output} ({n:,} rows)")
        print("NOTE: the per-config files are still required; do not delete "
              "or move them.")
    else:
        est_gb = total * ny * nx * 6 / 1e9
        print(f"copying (~{est_gb:.1f} GB uncompressed)...")
        n = build_copy(sources, ny, nx, args.output)
        print(f"wrote {args.output} ({n:,} rows)")


if __name__ == "__main__":
    main()
