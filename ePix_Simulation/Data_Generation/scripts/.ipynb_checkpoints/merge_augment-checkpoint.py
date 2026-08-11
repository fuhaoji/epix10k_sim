#!/usr/bin/env python3
"""
merge_and_augment.py
====================
Merge per-config shot files under <date-dir>/shots/ into a single dataset at
<date-dir>/epix_sim_data_<date>.h5, and in the same pass write two additional
sibling datasets that hold augmented copies of EdepMap:

    EdepMap_aug_fit   (edep - shift) + N(0, noise_width),        clipped >= 0
    EdepMap_aug_vary  same, with (shift, noise_width) sampled per config

Every other dataset in a shot file is concatenated verbatim along axis 0.
Dataset schemas must match across all shot files (same tail shape and dtype);
the leading axis (shot count) may differ per file and is summed.

Example
-------
    python merge_and_augment.py \\
        --date-dir /sdf/scratch/.../data/08052026 \\
        --shift 6.9790 --noise-width 9.9109 \\
        --shift-delta 0.5 --noise-delta 1.5
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np


# ────────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--date-dir", required=True, type=Path,
                   help="Directory containing shots/, e.g. .../data/08052026")
    p.add_argument("--shots-subdir", default="shots",
                   help="Name of the shots subdirectory (default: shots)")
    p.add_argument("--pattern", default="*.h5",
                   help="Glob pattern for shot files (default: *.h5)")
    p.add_argument("--output", type=Path, default=None,
                   help="Output file (default: <date-dir>/epix_sim_data_<date>.h5)")

    p.add_argument("--edep-key", default="EdepMap",
                   help="Name of the EdepMap dataset (default: EdepMap)")
    p.add_argument("--fit-key", default="EdepMap_aug_fit",
                   help="Output dataset for fitted aug (default: EdepMap_aug_fit)")
    p.add_argument("--vary-key", default="EdepMap_aug_vary",
                   help="Output dataset for varied aug (default: EdepMap_aug_vary)")

    p.add_argument("--shift", type=float, default=6.9790)
    p.add_argument("--noise-width", type=float, default=9.9109)
    p.add_argument("--shift-delta", type=float, default=0.5)
    p.add_argument("--noise-delta", type=float, default=1.5)

    p.add_argument("--config-mode", choices=["file", "fixed"], default="file",
                   help="How to define a 'config' for varied augmentation: "
                        "'file' = one config per shot file (default, natural "
                        "for one-sim-per-file layouts); "
                        "'fixed' = every --shots-per-config shots is a new "
                        "config (matches the original augment_worker.py).")
    p.add_argument("--shots-per-config", type=int, default=540,
                   help="Only used with --config-mode fixed (default: 540)")

    p.add_argument("--exact-seed", type=int, default=42,
                   help="Seed for fitted-mode noise (default: 42)")
    p.add_argument("--varied-seed", type=int, default=7,
                   help="Seed for varied-mode param + noise draws (default: 7)")

    p.add_argument("--compression", type=int, default=4)
    p.add_argument("--force", action="store_true",
                   help="Overwrite the output file if it exists")
    p.add_argument("--dry-run", action="store_true",
                   help="Scan only; report schema and counts, do not write")
    return p.parse_args()


# ────────────────────────────────────────────────────────────────────────
# Core augmentation (vectorised over the leading axis)
# ────────────────────────────────────────────────────────────────────────
def apply_fit_batch(arr: np.ndarray,
                    shift: float,
                    noise_width: float,
                    rng: np.random.Generator) -> np.ndarray:
    """(edep - shift) + N(0, noise_width), clipped to >= 0."""
    out = arr.astype(np.float32, copy=True)
    out -= shift
    out += rng.normal(0.0, noise_width, size=out.shape).astype(np.float32)
    np.clip(out, 0.0, None, out=out)
    return out


# ────────────────────────────────────────────────────────────────────────
# Schema discovery
# ────────────────────────────────────────────────────────────────────────
def collect_datasets(fh: h5py.File) -> Dict[str, h5py.Dataset]:
    """Return {full_name: dataset} for every dataset in fh, including nested."""
    out: Dict[str, h5py.Dataset] = {}

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            out[name] = obj

    fh.visititems(visit)
    return out


def scan_shot_files(
    shot_files: List[Path],
    edep_key: str,
) -> Tuple[Dict[str, dict], List[int]]:
    """Discover the dataset schema from the first shot file and validate it
    against every other file. Return the schema and per-file shot counts.

    schema[name] = {"tail": tuple, "dtype": np.dtype, "attrs": dict}
    """
    schema: Dict[str, dict] = {}
    counts: List[int] = []

    for i, path in enumerate(shot_files):
        with h5py.File(path, "r") as fh:
            datasets = collect_datasets(fh)
            if edep_key not in datasets:
                raise KeyError(f"{path}: missing '{edep_key}' dataset")

            n = datasets[edep_key].shape[0]
            counts.append(n)

            if i == 0:
                for name, ds in datasets.items():
                    schema[name] = {
                        "tail": tuple(ds.shape[1:]),
                        "dtype": ds.dtype,
                        "attrs": {k: ds.attrs[k] for k in ds.attrs},
                    }
                # every dataset must share the leading axis with EdepMap
                for name, info in schema.items():
                    if datasets[name].shape[0] != n:
                        raise ValueError(
                            f"{path}: dataset '{name}' has leading axis "
                            f"{datasets[name].shape[0]} but {edep_key} has "
                            f"{n}; only per-shot datasets are supported. "
                            f"Either remove '{name}' from the shot files or "
                            f"extend this script to handle singleton datasets."
                        )
            else:
                for name, info in schema.items():
                    if name not in datasets:
                        raise KeyError(f"{path}: missing dataset '{name}'")
                    ds = datasets[name]
                    if tuple(ds.shape[1:]) != info["tail"]:
                        raise ValueError(
                            f"{path}: '{name}' tail {ds.shape[1:]} != "
                            f"{info['tail']} from first file"
                        )
                    if ds.dtype != info["dtype"]:
                        raise ValueError(
                            f"{path}: '{name}' dtype {ds.dtype} != "
                            f"{info['dtype']} from first file"
                        )
                    if ds.shape[0] != n:
                        raise ValueError(
                            f"{path}: '{name}' shape[0]={ds.shape[0]} != "
                            f"{edep_key} shape[0]={n}"
                        )

    return schema, counts


# ────────────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────────────
def main() -> None:
    args = parse_args()
    t0 = time.time()

    date_dir: Path = args.date_dir.resolve()
    date_tag: str = date_dir.name
    shots_dir: Path = date_dir / args.shots_subdir

    if not shots_dir.is_dir():
        sys.exit(f"ERROR: shots directory not found: {shots_dir}")

    shot_files = sorted(shots_dir.glob(args.pattern))
    if not shot_files:
        sys.exit(f"ERROR: no files matching '{args.pattern}' in {shots_dir}")

    output_path: Path = (
        args.output if args.output is not None
        else date_dir / f"epix_sim_data_{date_tag}.h5"
    )

    print(f"Date dir:      {date_dir}")
    print(f"Shots dir:     {shots_dir}")
    print(f"Output:        {output_path}")
    print(f"Shot files:    {len(shot_files)}")
    print("Scanning shot files for schema and shot counts...")

    schema, counts = scan_shot_files(shot_files, args.edep_key)
    n_total = sum(counts)
    edep_tail = schema[args.edep_key]["tail"]

    print(f"Total shots:   {n_total}")
    print(f"{args.edep_key} tail: {edep_tail}")
    print(f"Datasets:      {list(schema)}")

    if args.dry_run:
        print("\n[dry-run] Skipping output write.")
        return

    if output_path.exists():
        if not args.force:
            sys.exit(f"ERROR: {output_path} exists. Pass --force to overwrite.")
        output_path.unlink()

    # Refuse to clobber existing input keys with augmented keys
    for aug_name in (args.fit_key, args.vary_key):
        if aug_name in schema:
            sys.exit(
                f"ERROR: augmentation key '{aug_name}' already exists in "
                f"shot files; pass --fit-key/--vary-key to rename."
            )

    # ── Pre-sample per-config varied parameters (deterministic, global) ──
    rng_vary_params = np.random.default_rng(args.varied_seed)
    if args.config_mode == "file":
        n_configs = len(shot_files)
    else:  # fixed
        n_configs = (n_total + args.shots_per_config - 1) // args.shots_per_config

    cfg_shifts = rng_vary_params.uniform(
        args.shift - args.shift_delta,
        args.shift + args.shift_delta,
        size=n_configs,
    ).astype(np.float32)
    cfg_noises = rng_vary_params.uniform(
        args.noise_width - args.noise_delta,
        args.noise_width + args.noise_delta,
        size=n_configs,
    ).astype(np.float32)

    # Independent RNGs for the per-pixel noise draws in each aug channel
    rng_fit_noise = np.random.default_rng(args.exact_seed)
    rng_vary_noise = np.random.default_rng(args.varied_seed + 1)

    print(f"config-mode:   {args.config_mode}  (n_configs={n_configs})")
    print(f"shift ~ U({args.shift-args.shift_delta:.4f}, "
          f"{args.shift+args.shift_delta:.4f})")
    print(f"noise ~ U({args.noise_width-args.noise_delta:.4f}, "
          f"{args.noise_width+args.noise_delta:.4f})")

    # ── Create output file ─────────────────────────────────────────────
    with h5py.File(output_path, "w") as f_out:

        # Allocate all input-mirrored datasets
        for name, info in schema.items():
            tail = info["tail"]
            ds = f_out.create_dataset(
                name,
                shape=(n_total, *tail),
                dtype=info["dtype"],
                chunks=(1, *tail) if tail else None,
                compression="gzip",
                compression_opts=args.compression,
                shuffle=True,
            )
            for k, v in info["attrs"].items():
                ds.attrs[k] = v

        # Allocate augmented datasets
        for aug_name in (args.fit_key, args.vary_key):
            f_out.create_dataset(
                aug_name,
                shape=(n_total, *edep_tail),
                dtype=np.float32,
                chunks=(1, *edep_tail),
                compression="gzip",
                compression_opts=args.compression,
                shuffle=True,
            )
        f_out[args.fit_key].attrs["derived_from"] = args.edep_key
        f_out[args.fit_key].attrs["augmentation"] = "fit"
        f_out[args.vary_key].attrs["derived_from"] = args.edep_key
        f_out[args.vary_key].attrs["augmentation"] = "vary"

        # Provenance
        f_out.attrs["date"] = date_tag
        f_out.attrs["source_shots_dir"] = str(shots_dir)
        f_out.attrs["n_shot_files"] = len(shot_files)
        f_out.attrs["shot_file_names"] = np.array(
            [p.name for p in shot_files], dtype=h5py.string_dtype()
        )
        f_out.attrs["shot_file_counts"] = np.array(counts, dtype=np.int64)
        f_out.attrs["shift"] = args.shift
        f_out.attrs["noise_width"] = args.noise_width
        f_out.attrs["shift_delta"] = args.shift_delta
        f_out.attrs["noise_delta"] = args.noise_delta
        f_out.attrs["config_mode"] = args.config_mode
        f_out.attrs["shots_per_config"] = args.shots_per_config
        f_out.attrs["exact_seed"] = args.exact_seed
        f_out.attrs["varied_seed"] = args.varied_seed
        f_out.attrs["cfg_shifts"] = cfg_shifts
        f_out.attrs["cfg_noises"] = cfg_noises

        # ── Merge + augment file by file ───────────────────────────────
        offset = 0
        for f_idx, (path, n_file) in enumerate(zip(shot_files, counts)):
            t_file = time.time()
            with h5py.File(path, "r") as f_in:
                # 1. copy every dataset verbatim
                for name in schema:
                    f_out[name][offset:offset + n_file] = f_in[name][:]

                # 2. fitted augmentation (constant shift/noise, batched)
                edep = f_in[args.edep_key][:].astype(np.float32)
                f_out[args.fit_key][offset:offset + n_file] = apply_fit_batch(
                    edep, args.shift, args.noise_width, rng_fit_noise,
                )

                # 3. varied augmentation
                if args.config_mode == "file":
                    s = float(cfg_shifts[f_idx])
                    nw = float(cfg_noises[f_idx])
                    vary_buf = apply_fit_batch(edep, s, nw, rng_vary_noise)
                else:  # fixed
                    global_idx = np.arange(offset, offset + n_file)
                    cfg_idx = global_idx // args.shots_per_config
                    uniq, group_starts = np.unique(cfg_idx, return_index=True)
                    edges = np.concatenate([group_starts, np.array([n_file])])
                    vary_buf = np.empty((n_file, *edep_tail), dtype=np.float32)
                    for k, cid in enumerate(uniq):
                        a, b = edges[k], edges[k + 1]
                        vary_buf[a:b] = apply_fit_batch(
                            edep[a:b],
                            float(cfg_shifts[cid]),
                            float(cfg_noises[cid]),
                            rng_vary_noise,
                        )
                f_out[args.vary_key][offset:offset + n_file] = vary_buf

            elapsed = time.time() - t_file
            print(f"[{f_idx+1:>5}/{len(shot_files)}] "
                  f"{path.name} → rows [{offset}, {offset+n_file}) "
                  f"({n_file} shots, {elapsed:.1f}s)", flush=True)
            offset += n_file

        assert offset == n_total, (offset, n_total)

    total = time.time() - t0
    print(f"\nDone. {n_total} shots merged and augmented in {total:.1f}s.")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()