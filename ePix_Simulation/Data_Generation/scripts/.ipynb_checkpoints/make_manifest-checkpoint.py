#!/usr/bin/env python3
"""
Generate a reproducible manifest of simulation configs.
A "config" is one PixelSim process: one detector thickness, one output .h5
file, and SHOTS_PER_CONFIG rows in that file.

Everything is derived from a single --master-seed, so the manifest (and
therefore the entire dataset) is reproducible from one integer. Regenerating
the manifest with the same seed and the same --n-configs yields identical
configs, which is what makes resume-after-preemption safe.

--n-configs specifies configs PER beam energy.
Total configs produced = n_configs × len(beam_energies_mev).

Usage
-----
    python3 make_manifest.py --n-configs 1482 --out-dir ../outputs

With the default five energies (2.0, 2.3, 2.7, 3.12, 3.4 MeV) this produces
1482 × 5 = 7 410 configs and 7 410 × 540 = 4 001 400 total shots.

Writes:
    <out-dir>/configs.csv        one row per config
    <out-dir>/dataset_meta.json  global parameters (read by write_macro.py)
"""
import argparse
import csv
import json
import os
import numpy as np

SEED_MAX = 2**31 - 1  # /random/setSeeds wants positive 32-bit values


def child_rng(master_seed: int, *key: int) -> np.random.Generator:
    """Independent, reproducible RNG stream for a given (energy_idx, config_idx) key."""
    return np.random.default_rng(
        np.random.SeedSequence(entropy=master_seed, spawn_key=tuple(key))
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--n-configs", type=int, required=True,
        help="configs PER beam energy "
             "(total configs = n-configs × number-of-energies)",
    )
    p.add_argument("--shots-per-config", type=int, default=540)
    p.add_argument("--master-seed", type=int, default=20260729)
    p.add_argument(
        "--elec-min", type=int, default=5000,
        help="inclusive lower bound on electrons per shot",
    )
    p.add_argument(
        "--elec-max", type=int, default=8000,
        help="inclusive upper bound on electrons per shot",
    )
    p.add_argument(
        "--elec-mode", choices=["per_config", "per_shot"], default="per_config",
        help=(
            "per_config: one electron count reused by all shots in a config. "
            "per_shot: redraw for every shot -- gives denser sampling of the "
            "electron-count axis."
        ),
    )
    p.add_argument("--thick-min", type=float, default=497.0, help="um")
    p.add_argument("--thick-max", type=float, default=503.0, help="um")
    p.add_argument(
        "--beam-energies-mev", type=float, nargs="+",
        default=[2.0, 2.3, 2.7, 3.12, 3.4],
        help=(
            "beam energies in MeV to simulate. One independent block of "
            "n-configs configs is generated per energy, each with its own "
            "randomly drawn thickness and electron count. "
            "(default: 2.0 2.3 2.7 3.12 3.4)"
        ),
    )
    p.add_argument("--out-dir", default="/sdf/scratch/lcls/ds/ued/ued1015999/scratch/dhruv/outputs")
    args = p.parse_args()

    # ------------------------------------------------------------------ checks
    if args.elec_min > args.elec_max:
        p.error("--elec-min must not exceed --elec-max")
    if args.thick_min > args.thick_max:
        p.error("--thick-min must not exceed --thick-max")
    if not args.beam_energies_mev:
        p.error("--beam-energies-mev must contain at least one value")

    os.makedirs(args.out_dir, exist_ok=True)

    n_energies = len(args.beam_energies_mev)

    # ---------------------------------------------------------- build row list
    rows = []
    global_cid = 0  # monotonically increasing config_id across all energies

    for eidx, energy in enumerate(args.beam_energies_mev):
        for local_cid in range(args.n_configs):
            # RNG keyed on (energy_index, local_config_id) so every
            # (energy, config) pair is fully independent and reproducible.
            rng = child_rng(args.master_seed, eidx, local_cid)

            thickness = float(rng.uniform(args.thick_min, args.thick_max))

            if args.elec_mode == "per_config":
                n_elec = int(rng.integers(args.elec_min, args.elec_max + 1))
            else:
                n_elec = -1  # drawn per shot inside write_macro.py

            rows.append({
                "config_id":       global_cid,
                "energy_index":    eidx,          # 0-based index into beam_energies_mev
                "beam_energy_mev": energy,         # explicit label for .h5 metadata
                "thickness_um":    round(thickness, 4),
                "n_electrons":     n_elec,
            })
            global_cid += 1

    # --------------------------------------------------------------- write CSV
    csv_path = os.path.join(args.out_dir, "configs.csv")
    fieldnames = [
        "config_id", "energy_index", "beam_energy_mev",
        "thickness_um", "n_electrons",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # ------------------------------------------------------------- write meta
    meta = vars(args).copy()
    meta.pop("out_dir")
    meta["n_energies"]    = n_energies
    meta["total_configs"] = args.n_configs * n_energies
    meta["total_shots"]   = args.n_configs * n_energies * args.shots_per_config

    meta_path = os.path.join(args.out_dir, "dataset_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # --------------------------------------------------------------- summary
    print(
        f"wrote {csv_path}  "
        f"({len(rows)} configs: "
        f"{n_energies} energies × {args.n_configs} configs each)"
    )
    print(f"wrote {meta_path}")
    print(f"beam energies (MeV): {args.beam_energies_mev}")
    print(f"total configs : {meta['total_configs']:,}")
    print(f"total shots   : {meta['total_shots']:,}")

    if args.elec_mode == "per_config":
        counts = [r["n_electrons"] for r in rows]
        print(f"distinct electron counts sampled: {len(set(counts))}")
        zeros = sum(1 for c in counts if c == 0)
        if zeros:
            print(
                f"WARNING: {zeros} config(s) drew 0 electrons -> "
                f"{zeros * args.shots_per_config} byte-identical empty rows"
            )


if __name__ == "__main__":
    main()