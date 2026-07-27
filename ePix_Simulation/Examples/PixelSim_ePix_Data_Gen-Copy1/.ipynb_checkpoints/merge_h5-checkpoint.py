#!/usr/bin/env python3
"""
Merge per-job EdepMap/EntryMap HDF5 files produced by the Geant4 ePix
simulation into a single HDF5 file for ML training.

Each per-job file (written by RunAction::WriteHDF5) contains two 2D
datasets, "EdepMap" (noisy input) and "EntryMap" (clean ground truth),
plus "n_events" / "total_edep_keV" attributes. This script stacks all of
them into two 3D datasets of shape (N_shots, NX, NY) in one output file.

Usage:
    python3 merge_h5.py <input_dir> <output_file> [--pattern "sim_*.h5"] [--delete]
"""
import argparse
import glob
import os
import re
import sys

import h5py


def parse_metadata(filename):
    """Extract electron count and run index from a filename like
    sim_10000_e-_run_003.h5. Returns (-1, -1) if it doesn't match."""
    m = re.search(r"sim_(\d+)_e-_run_(\d+)", os.path.basename(filename))
    if m:
        return int(m.group(1)), int(m.group(2))
    return -1, -1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", help="Directory containing per-job .h5 files")
    parser.add_argument("output_file", help="Path to write the merged .h5 file")
    parser.add_argument("--pattern", default="sim_*.h5",
                         help="Glob pattern for per-job files (default: sim_*.h5)")
    parser.add_argument("--delete", action="store_true",
                         help="Delete per-job files after a successful merge")
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.input_dir, args.pattern)))
    if not files:
        print(f"No files matching {args.pattern} found in {args.input_dir}")
        sys.exit(1)

    with h5py.File(files[0], "r") as f0:
        nx, ny = f0["EdepMap"].shape

    n = len(files)
    print(f"Merging {n} files ({nx}x{ny} maps) into {args.output_file} ...")

    written = []
    with h5py.File(args.output_file, "w") as out:
        edep_ds = out.create_dataset(
            "EdepMap", shape=(n, nx, ny), maxshape=(None, nx, ny), dtype="float32",
            chunks=(1, nx, ny), compression="gzip", compression_opts=4)
        entry_ds = out.create_dataset(
            "EntryMap", shape=(n, nx, ny), maxshape=(None, nx, ny), dtype="float32",
            chunks=(1, nx, ny), compression="gzip", compression_opts=4)
        n_elecs_ds = out.create_dataset("n_electrons", shape=(n,), maxshape=(None,), dtype="int32")
        run_idx_ds = out.create_dataset("run_index", shape=(n,), maxshape=(None,), dtype="int32")
        n_events_ds = out.create_dataset("n_events", shape=(n,), maxshape=(None,), dtype="int32")

        i = 0
        for fpath in files:
            try:
                with h5py.File(fpath, "r") as f:
                    edep_ds[i] = f["EdepMap"][:]
                    entry_ds[i] = f["EntryMap"][:]
                    n_events_ds[i] = f.attrs.get("n_events", -1)
            except (OSError, KeyError) as e:
                print(f"  skipping {fpath}: {e}")
                continue
            nelec, ridx = parse_metadata(fpath)
            n_elecs_ds[i] = nelec
            run_idx_ds[i] = ridx
            written.append(fpath)
            i += 1

        if i < n:
            # Shrink datasets to the number actually written successfully.
            for ds in (edep_ds, entry_ds, n_elecs_ds, run_idx_ds, n_events_ds):
                ds.resize((i,) + ds.shape[1:])

    print(f"Wrote {len(written)}/{n} shots to {args.output_file}")

    if args.delete:
        for fpath in written:
            os.remove(fpath)
        print(f"Deleted {len(written)} per-job files")


if __name__ == "__main__":
    main()