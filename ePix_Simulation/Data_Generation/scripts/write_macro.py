#!/usr/bin/env python3
"""
Write the Geant4 macro for one config, skipping shots already in the output.

Prints the number of shots the macro will run to stdout (0 means the config is
already complete and PixelSim should not be launched at all).

Usage
-----
    n=$(python3 write_macro.py --meta-dir ../outputs --config-id 17 \
                               --output-h5 ../outputs/shots/config_000017.h5 \
                               --macro-out ./macros/config_000017.mac)
    [ "$n" -gt 0 ] && ./PixelSim ./macros/config_000017.mac
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

SEED_MAX = 2**31 - 1


def child_rng(master_seed, *key):
    return np.random.default_rng(
        np.random.SeedSequence(entropy=master_seed, spawn_key=tuple(key))
    )


def existing_rows(path):
    """Rows already written to the output file (0 if absent/unreadable)."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return 0
    try:
        import h5py
        with h5py.File(path, "r") as f:
            # All five datasets grow together; the shortest bounds what is
            # trustworthy. In practice they are equal.
            return min(int(f[k].shape[0]) for k in
                       ("EdepMap", "EntryMap", "num_electrons",
                        "beam_energy_MeV", "detector_thickness_um"))
    except Exception as e:  # corrupt or partially written -> start over
        print(f"# could not read {path} ({e}); regenerating from scratch",
              file=sys.stderr)
        os.remove(path)
        return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--meta-dir", required=True,
                   help="directory holding configs.csv and dataset_meta.json")
    p.add_argument("--config-id", type=int, required=True)
    p.add_argument("--output-h5", required=True)
    p.add_argument("--macro-out", required=True)
    p.add_argument("--verbose-geant4", action="store_true",
                   help="keep Geant4's default chatter (off by default: at "
                        "540 runs per process the log dominates the I/O)")
    args = p.parse_args()

    with open(os.path.join(args.meta_dir, "dataset_meta.json")) as f:
        meta = json.load(f)

    cfg = None
    with open(os.path.join(args.meta_dir, "configs.csv")) as f:
        for row in csv.DictReader(f):
            if int(row["config_id"]) == args.config_id:
                cfg = row
                break
    if cfg is None:
        raise SystemExit(f"config_id {args.config_id} not in configs.csv")

    thickness = float(cfg["thickness_um"])
    shots = int(meta["shots_per_config"])

    # --- electron counts for every shot in this config ---------------------
    if meta["elec_mode"] == "per_config":
        n_elec = [int(cfg["n_electrons"])] * shots
    else:
        rng = child_rng(meta["master_seed"], args.config_id, 1)
        n_elec = rng.integers(meta["elec_min"], meta["elec_max"] + 1,
                              size=shots).tolist()

    # Geant4 treats /run/beamOn 0 as a "fake run": the event loop is skipped
    # AND so are BeginOfRunAction/EndOfRunAction, so no row would be written
    # and the file would silently come up short. Clamp to 1. See README --
    # if you want genuinely empty frames, add them deliberately rather than
    # letting them fall out of the uniform draw.
    n_clamped = sum(1 for n in n_elec if n < 1)
    n_elec = [max(1, int(n)) for n in n_elec]
    if n_clamped:
        print(f"# clamped {n_clamped} shot(s) from 0 to 1 electron",
              file=sys.stderr)

    done = existing_rows(args.output_h5)
    remaining = n_elec[done:]

    os.makedirs(os.path.dirname(os.path.abspath(args.macro_out)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_h5)), exist_ok=True)

    if not remaining:
        # Nothing to do; still emit a macro so the file path is stable.
        with open(args.macro_out, "w") as m:
            m.write("# config already complete\n")
        print(0)
        return

    # Seed depends on the resume point, so a restarted config does not replay
    # the shots it already finished.
    srng = child_rng(meta["master_seed"], args.config_id, 2, done)
    seed1, seed2 = (int(v) for v in srng.integers(1, SEED_MAX, size=2))

    with open(args.macro_out, "w") as m:
        w = m.write
        w(f"# config {args.config_id}: thickness={thickness} um, "
          f"resuming at row {done}, {len(remaining)} shots to run\n")
        if not args.verbose_geant4:
            w("/control/verbose 0\n")
            w("/run/verbose 0\n")
            w("/event/verbose 0\n")
            w("/tracking/verbose 0\n")
            w("/run/printProgress 0\n")
        # Thickness MUST precede /run/initialize.
        w(f"/det/thicknessUm {thickness:.4f}\n")
        w("/run/initialize\n")
        w("/run/setCut 1 um\n")
        w(f"/random/setSeeds {seed1} {seed2}\n")
        w(f"/sim/beamEnergyMeV {float(cfg['beam_energy_mev']):.6f}\n")
        w(f"/h5/fileName {args.output_h5}\n")
        for n in remaining:
            w(f"/run/beamOn {n}\n")

    print(len(remaining))


if __name__ == "__main__":
    main()
