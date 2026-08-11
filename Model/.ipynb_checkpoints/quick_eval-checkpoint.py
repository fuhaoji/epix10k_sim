# quick_eval.py
#
# Evaluates a trained EdepMap -> EntryMap rate model.
#
# The previous version silently mis-read new-format checkpoints in three ways,
# each of which alone produces garbage:
#
#   1. It looked for "edep_mean"/"edep_std".  New checkpoints store
#      "edep_scale".  ckpt.get(..., 1.0) then fed the network unscaled input
#      (~179x too large) without complaint.
#   2. It built UNet() with the default out_activation="softplus" regardless of
#      what was trained.  The current head is identity.
#   3. It never applied exp().  The head emits a LOG rate; lambda = exp(z).
#
# So this file now (a) reads the architecture and preprocessing off the
# checkpoint rather than assuming, (b) refuses to run silently if the
# checkpoint is missing the keys it needs, and (c) hard-fails on an
# order-of-magnitude count sanity check before producing any plots.

import os
import json
import argparse

import numpy as np
import h5py
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import UNet
from train import (build_config_splits, decode_counts,
                   decode_counts_constrained, CountMetrics)


Z_CLAMP = (-20.0, 12.0)


# ----------------------------------------------------------------------------
# checkpoint loading
# ----------------------------------------------------------------------------

def load_checkpoint(path, device, strict=True):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if not (isinstance(ckpt, dict) and "model_state" in ckpt):
        raise ValueError(f"{path} is not a training checkpoint (no 'model_state').")

    missing = [k for k in ("edep_scale", "out_activation", "rate_parameterization")
               if k not in ckpt]
    if missing:
        msg = (f"Checkpoint {path} is missing {missing}. This is a pre-rewrite "
               f"checkpoint; interpreting it with the current defaults would "
               f"produce nonsense predictions.")
        if strict:
            raise ValueError(msg + "  Pass --allow_legacy to force legacy handling.")
        print(f"[warn] {msg}  Falling back to legacy (softplus, direct rate).")

    cfg = dict(
        base_ch=ckpt.get("base_ch", 32),
        out_activation=ckpt.get("out_activation", "softplus"),
        rate=ckpt.get("rate_parameterization", "direct"),
        max_count=ckpt.get("max_count", 3),
        threshold=ckpt.get("threshold", 0.5),
        multi_step=ckpt.get("multi_step", 1.0),
        split=ckpt.get("split", None),
        epoch=ckpt.get("epoch", -1),
    )
    if "edep_scale" in ckpt:
        cfg["edep_mean"], cfg["edep_scale"] = 0.0, float(ckpt["edep_scale"])
    else:
        cfg["edep_mean"] = float(ckpt.get("edep_mean", 0.0))
        cfg["edep_scale"] = float(ckpt.get("edep_std", 1.0))

    model = UNet(base_ch=cfg["base_ch"], out_activation=cfg["out_activation"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    print(f"Loaded {path} (epoch {cfg['epoch']})")
    print(f"  head={cfg['out_activation']}  rate={cfg['rate']}  "
          f"edep_scale={cfg['edep_scale']:.6g}  threshold={cfg['threshold']:.3f}  "
          f"multi_step={cfg['multi_step']:.3f}")
    return model, cfg


def recalibrate_batchnorm(model, h5_path, idxs, cfg, device, n_frames=256,
                          batch_size=8, momentum=0.05, max_ratio_drift=1.5):
    """
    Blend BatchNorm running stats toward this split -- WARM start, not a reset.

    An earlier version called bn.reset_running_stats() (mean=0, var=1) before
    recomputing from scratch. On an 18-layer BatchNorm U-Net that destroyed
    calibration rather than fixing it: with the conv weights frozen and all 18
    layers simultaneously thrown back to an untrained initial state, small
    per-layer estimation noise from a 64-frame sample compounded through the
    stack (especially through skip-connection concatenations, where two
    branches can end up on very different re-estimated scales) into a
    consistent ~2x inflation of the final rate -- confirmed by comparing
    against a run without recalibration: sum(lambda) landed within ~1% of
    train.py's own internal validation for the identical checkpoint and
    split, while the reset-based recalibration put it at 2.2x. A near-uniform
    multiplicative blowup like that is the signature of a roughly constant
    shift in log-rate space, i.e. exactly what a miscalibrated BN affine
    transform two components upstream of a log-rate head produces.

    This version keeps the TRAINED running stats as the starting point and
    exponentially blends a small step (`momentum`) toward the new split's
    batch statistics per forward pass, the same mechanism BatchNorm uses
    online during normal training -- just resumed briefly on new data instead
    of restarted from nothing. A model that needs no correction is now
    perturbed only slightly; a model that needs a real correction still gets
    one, just not a destructive one.

    Aborts (raises) if the recalibration itself moves sum(lambda) on a probe
    batch by more than `max_ratio_drift`, since a large shift from this
    supposedly-gentle operation means something is wrong with the
    calibration process itself, not with the model -- exactly the failure
    this function had before.
    """
    bn_layers = [m for m in model.modules()
                if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d,
                                 torch.nn.BatchNorm3d, torch.nn.SyncBatchNorm))]
    if not bn_layers:
        print("[recalibrate_bn] model has no BatchNorm layers; nothing to do.")
        return

    rng = np.random.default_rng(0)
    take = min(n_frames, len(idxs))
    sel = np.sort(rng.choice(idxs, size=take, replace=False))

    with h5py.File(h5_path, "r") as f:
        probe_raw = f["EdepMap"][sel[:batch_size]].astype(np.float32)
    probe = (torch.from_numpy(probe_raw).to(device) - cfg["edep_mean"]) / cfg["edep_scale"]
    with torch.no_grad():
        z0 = model(probe[:, None])
    lam0_sum = float(torch.exp(z0.float().clamp(-20.0, 12.0)).sum().item())

    for bn in bn_layers:
        bn.momentum = momentum   # blend, do NOT reset_running_stats()

    model.train()
    with torch.no_grad(), h5py.File(h5_path, "r") as f:
        for s in range(0, len(sel), batch_size):
            batch_idx = sel[s:s + batch_size]
            raw = f["EdepMap"][batch_idx].astype(np.float32)
            x = (torch.from_numpy(raw).to(device) - cfg["edep_mean"]) / cfg["edep_scale"]
            model(x[:, None])
    model.eval()

    with torch.no_grad():
        z1 = model(probe[:, None])
    lam1_sum = float(torch.exp(z1.float().clamp(-20.0, 12.0)).sum().item())
    drift = lam1_sum / max(lam0_sum, 1e-8)

    print(f"[recalibrate_bn] blended {len(bn_layers)} BatchNorm layer(s) toward "
          f"{take} frames (momentum={momentum}). Probe-batch lambda sum moved "
          f"{lam0_sum:.1f} -> {lam1_sum:.1f} ({drift:.3f}x).")
    if not (1.0 / max_ratio_drift < drift < max_ratio_drift):
        raise SystemExit(
            f"\nABORT: recalibration itself shifted predictions by {drift:.2f}x on a "
            f"held-out probe batch, more than the {max_ratio_drift}x safety margin. That "
            f"is recalibration corrupting the model, not correcting it. Do not trust "
            f"this checkpoint's stats for this operation -- rerun WITHOUT --recalibrate_bn "
            f"to see the model's real (uncorrupted) performance instead.")


def predict_rate(model, edep_raw, cfg, device):
    """Raw EdepMap frame(s) -> lambda (expected electrons per pixel)."""
    x = (edep_raw - cfg["edep_mean"]) / cfg["edep_scale"]
    if x.dim() == 2:
        x = x[None, None]
    elif x.dim() == 3:
        x = x[:, None]
    with torch.no_grad():
        z = model(x.to(device))
    if cfg["rate"] == "log":
        return torch.exp(z.float().clamp(*Z_CLAMP))
    return z.float().clamp_min(0.0)


# ----------------------------------------------------------------------------
# diagnostics
# ----------------------------------------------------------------------------

def label_components(mask):
    """
    4-connected component labeling, pure numpy (no scipy dependency). mask is
    a 2D boolean array. Returns an int array of the same shape where each
    connected region of True pixels gets its own positive label and False
    pixels are 0.
    """
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    mask = mask.cpu().numpy() if torch.is_tensor(mask) else mask
    cur = 0
    for i0 in range(h):
        for j0 in range(w):
            if not mask[i0, j0] or labels[i0, j0]:
                continue
            cur += 1
            stack = [(i0, j0)]
            labels[i0, j0] = cur
            while stack:
                i, j = stack.pop()
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ni, nj = i + di, j + dj
                    if 0 <= ni < h and 0 <= nj < w and mask[ni, nj] and not labels[ni, nj]:
                        labels[ni, nj] = cur
                        stack.append((ni, nj))
    return labels


def track_vs_isolated_report(edep_raw, entry, dec, edep_scale, track_min_px=4,
                             energy_frac=0.05):
    """
    Splits true hits and predicted multi-electron pixels by whether they sit
    in a connected Edep cluster spanning >= track_min_px pixels ("track": a
    single electron's charge shared or scattered across several pixels) or a
    single isolated pixel ("isolated": unambiguous point deposit).

    If predicted doubles concentrate on track pixels far out of proportion to
    true doubles there, the model is mistaking path-length / charge-sharing
    energy for a second electron -- a genuine physics confound in the target
    definition, fixable by making tracks more visible as a distinct pattern
    (e.g. an auxiliary "is this pixel part of a track" head) or by discounting
    local energy that resembles charge sharing before it reaches the count
    head. If they are roughly proportionate to true doubles, or scattered
    independent of track structure, that points elsewhere (e.g. a train/eval
    normalization mismatch) rather than at the trails themselves.
    """
    sig = edep_raw > (energy_frac * edep_scale)
    comp = label_components(sig.cpu())
    sizes = np.bincount(comp.ravel())
    is_track = torch.from_numpy((sizes[comp] >= track_min_px)).to(edep_raw.device)

    true_hit = entry >= 1
    true_double = entry >= 2
    pred_double = dec >= 2
    extra_double = pred_double & ~true_double     # predicted 2+ where truth wasn't

    def frac(mask_a, mask_b):
        n = int(mask_a.sum().item())
        return (int((mask_a & mask_b).sum().item()) / n) if n else float("nan")

    return dict(
        true_hits_on_track=frac(true_hit, is_track),
        true_doubles_on_track=frac(true_double, is_track),
        pred_doubles_on_track=frac(pred_double, is_track),
        extra_doubles_on_track=frac(extra_double, is_track),
        n_true_double=int(true_double.sum().item()),
        n_pred_double=int(pred_double.sum().item()),
        n_extra_double=int(extra_double.sum().item()),
    )


def offset_profile(hit_true, hit_pred, max_r=3):
    """
    Fraction of true hits recovered within Chebyshev radius r, for r = 0..max_r.

    r=0 is strict recall; the r=0 -> r=1 jump is the size of the "found it, one
    pixel off" population.  With strict F1 ~0.70 against tolerant F1 ~0.96 this
    is the number that tells you whether to chase localization or detection.
    """
    got = []
    cur = hit_pred.float()
    for r in range(max_r + 1):
        if r > 0:
            cur = (F.max_pool2d(cur, 3, 1, 1) > 0).float()
        got.append(float((hit_true & (cur > 0)).sum().item()))
    return np.array(got)


def ambiguity_samples(lam, entry, max_pairs=200000):
    """
    For every true hit, the ratio lam[true pixel] / max(lam over its 3x3).

    A ratio near 1.0 on a *missed* hit means the network put essentially equal
    rate on the true pixel and a neighbour -- the entry point fell close enough
    to a pixel boundary that the charge cloud is near-symmetric and the pixel
    label is a coin flip.  That population is an irreducible ceiling on strict
    F1 at detector resolution, and no loss or architecture change removes it;
    only finer output resolution or a sub-pixel target does.  A ratio well
    below 1 means the network genuinely put the mass in the wrong place, which
    IS learnable.
    """
    nb_max = F.max_pool2d(lam[None, None], 3, 1, 1)[0, 0]
    m = entry >= 1
    if int(m.sum().item()) == 0:
        return None, None
    r = (lam[m] / nb_max[m].clamp_min(1e-12))
    won = (lam[m] >= nb_max[m] - 1e-9)
    if r.numel() > max_pairs:
        sel = torch.randperm(r.numel(), device=r.device)[:max_pairs]
        r, won = r[sel], won[sel]
    return r.cpu().numpy(), won.cpu().numpy()


def separability_samples(edep_raw, entry, max_pairs=200000):
    """
    Energy deposited in the 3x3 neighbourhood of each entry pixel, split by true
    multiplicity.  If the k=1 and k=2 distributions overlap heavily there is a
    Bayes floor on 1-vs-2 that no threshold or architecture change removes.
    """
    e3 = F.avg_pool2d(edep_raw[None, None], 3, 1, 1)[0, 0] * 9.0
    out = {}
    for k in (1, 2):
        m = entry == k
        n = int(m.sum().item())
        if n == 0:
            continue
        v = e3[m]
        if v.numel() > max_pairs:
            v = v[torch.randperm(v.numel(), device=v.device)[:max_pairs]]
        out[k] = v.cpu().numpy()
    return out


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--h5_path", required=True)
    p.add_argument("--ckpt", default="runs/unet_epix/best_model.pt")
    p.add_argument("--allow_legacy", action="store_true",
                   help="Permit pre-rewrite checkpoints (softplus head, direct rate).")
    p.add_argument("--split", default="val", choices=["val", "extrap", "train"])
    p.add_argument("--max_frames", type=int, default=200,
                   help="Frames to pool for metrics. Uses the SAME split the model "
                        "was validated on, not random rows from the whole file.")
    p.add_argument("--num_examples", type=int, default=4)
    p.add_argument("--crop", type=int, nargs=4, default=[0, 120, 0, 120],
                   metavar=("R0", "R1", "C0", "C1"))
    p.add_argument("--out_dir", default=".")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threshold", type=float, default=None,
                   help="Override the checkpoint's detection threshold.")
    p.add_argument("--multi_step", type=float, default=None)
    p.add_argument("--decode", default="threshold",
                   choices=["threshold", "constrained"],
                   help="'threshold' (default) = the F1-tuned ladder; conservative about "
                        "multiplicity. 'constrained' = floor(lambda/tau) with tau set so "
                        "the total matches sum(lambda) -- only valid when lambda is SHARP. "
                        "When lambda is spread across a charge cloud its independent-Poisson "
                        "assumption breaks and it converts confident singles into doubles; "
                        "see decode_counts_constrained in train.py.")
    p.add_argument("--out_path", default=None,
                   help="Deprecated alias; the directory part is used as --out_dir.")
    p.add_argument("--recalibrate_bn", action="store_true",
                   help="Reset and re-estimate BatchNorm running stats from THIS "
                        "split before evaluating. Cheap, no retraining. Try this "
                        "first if the model was trained on a mixture of files with "
                        "unequal oversampling and is now miscalibrated on one of them.")
    p.add_argument("--bn_recalib_frames", type=int, default=256)
    p.add_argument("--bn_recalib_momentum", type=float, default=0.05,
                   help="How much each recalibration batch shifts running stats. "
                        "Small = gentle blend toward this split; large = closer to a "
                        "full reset, which caused a ~2x miscalibration on this model.")
    p.add_argument("--track_diagnostic", action="store_true",
                   help="Report whether predicted multi-electron pixels concentrate "
                        "on connected Edep clusters (charge-sharing/track pixels) "
                        "vs isolated point deposits.")
    p.add_argument("--retune", action="store_true",
                   help="Re-sweep the detection threshold on this split.")
    args = p.parse_args()

    if args.out_path:
        d = os.path.dirname(args.out_path)
        args.out_dir = d if d else args.out_dir
        print(f"[note] --out_path is deprecated; writing to {args.out_dir}/")
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model, cfg = load_checkpoint(args.ckpt, device, strict=not args.allow_legacy)
    if args.threshold is not None:
        cfg["threshold"] = args.threshold
    if args.multi_step is not None:
        cfg["multi_step"] = args.multi_step

    with h5py.File(args.h5_path, "r") as f:
        n_rows = f["EdepMap"].shape[0]

    rec = cfg["split"]
    if isinstance(rec, dict):            # single-file checkpoint
        rec = [dict(rec, path=args.h5_path)]
    if rec is None:
        print("[warn] checkpoint has no split record; falling back to random rows, "
              "which may include training data.")
        rng = np.random.default_rng(args.seed)
        idxs = np.sort(rng.choice(n_rows, size=args.max_frames, replace=False))
    else:
        entry = next((r for r in rec if os.path.basename(r["path"])
                      == os.path.basename(args.h5_path)), None)
        if entry is None:
            raise SystemExit(
                f"{args.h5_path} was not one of the files this model was trained on "
                f"({[os.path.basename(r['path']) for r in rec]}). Evaluating on it "
                f"would have no held-out guarantee.")
        tr, va, ex, _ = build_config_splits(
            n_rows, entry["rows_per_config"], entry["val_frac"], entry["extrap_frac"],
            entry["row_stride"], entry["split_seed"])
        pool = {"train": tr, "val": va, "extrap": ex}[args.split]
        rng = np.random.default_rng(args.seed)
        take = min(args.max_frames, len(pool))
        idxs = np.sort(rng.choice(pool, size=take, replace=False))
        print(f"Evaluating on {take} frames from the '{args.split}' split of "
              f"{os.path.basename(args.h5_path)} ({len(pool)} available).")

    if args.recalibrate_bn:
        recalibrate_batchnorm(model, args.h5_path, idxs, cfg, device,
                              n_frames=args.bn_recalib_frames,
                              momentum=args.bn_recalib_momentum)

    thresholds = np.concatenate([np.linspace(0.02, 1.00, 50),
                                 np.linspace(1.05, 2.50, 30)]).astype(np.float32)
    m = CountMetrics(thresholds, cfg["max_count"], cfg["threshold"],
                     cfg["multi_step"], device)
    offsets = np.zeros(4)
    n_true_hits = 0.0
    sep = {1: [], 2: []}
    amb_r, amb_won = [], []
    frame_err = {"sum_lambda": [], "threshold": [], "constrained": []}
    track_stats = []
    sanity_done = False

    with h5py.File(args.h5_path, "r") as f:
        for i, idx in enumerate(idxs):
            edep = torch.from_numpy(f["EdepMap"][idx].astype(np.float32)).to(device)
            entry = torch.from_numpy(f["EntryMap"][idx].astype(np.float32)).to(device)
            lam = predict_rate(model, edep, cfg, device)[0, 0]

            if not sanity_done:
                sanity_done = True
                ratio = float(lam.sum().item()) / max(float(entry.sum().item()), 1.0)
                print(f"Sanity check: sum(lambda)/sum(true) = {ratio:.3f}")
                if not (0.5 < ratio < 2.0):
                    extra = (" --recalibrate_bn was applied this run -- rerun without it "
                            "to check whether recalibration itself is the cause before "
                            "suspecting the model or training data."
                            if args.recalibrate_bn else "")
                    raise SystemExit(
                        f"\nABORT: predicted total is {ratio:.2f}x the true total on the "
                        f"first frame -- outside the 0.5-2.0x tolerance.{extra} Otherwise "
                        f"check that edep_scale, out_activation and rate_parameterization "
                        f"in the checkpoint match how the model was trained.")

            n_true = float(entry.sum().item())
            n_lam = float(lam.sum().item())
            n_thr = float(decode_counts(lam, cfg["threshold"], cfg["multi_step"],
                                        cfg["max_count"]).sum().item())
            n_con = float(decode_counts_constrained(lam, round(n_lam)).sum().item())
            for key, v in (("sum_lambda", n_lam), ("threshold", n_thr),
                           ("constrained", n_con)):
                frame_err[key].append((v - n_true) / max(n_true, 1.0))

            m.update(lam[None, None], entry[None, None], 0.0)
            hit_true = (entry >= 1)[None, None]
            hit_pred = (lam >= cfg["threshold"])[None, None]
            offsets += offset_profile(hit_true, hit_pred)
            n_true_hits += float(hit_true.sum().item())

            if i < 20:  # these diagnostics need only a modest sample
                for k, v in separability_samples(edep, entry).items():
                    sep[k].append(v)
                r, w = ambiguity_samples(lam, entry)
                if r is not None:
                    amb_r.append(r); amb_won.append(w)
                if args.track_diagnostic:
                    dec_i = decode_counts_constrained(lam, round(float(lam.sum().item())))
                    track_stats.append(track_vs_isolated_report(
                        edep, entry, dec_i, cfg["edep_scale"]))

    if args.retune:
        _, best_t = m.sweep()
        print(f"Re-tuned threshold on this split: {best_t:.3f} "
              f"(checkpoint had {cfg['threshold']:.3f})")

    s = m.summary()
    print("\n=== metrics ===")
    print(f"  count bias (sum lambda, unrounded) : {s['count_bias']:+.4f}  "
          f"({s['pred_total']:.0f} pred vs {s['true_total']:.0f} true)")
    print(f"  tolerant detection (+/-1 px)       : F1={s['tol_f1']:.4f}  "
          f"P={s['tol_precision']:.4f}  R={s['tol_recall']:.4f}")
    print(f"  strict detection (best threshold)  : F1={s['strict_f1']:.4f} "
          f"@ t={s['best_threshold']:.3f}")
    print(f"  pixel accuracy                     : {s['pixel_acc']:.4f}  "
          f"(all-zeros floor {s['pixel_acc_floor']:.4f})")

    print("\n=== per-frame count error by decoder ===")
    print(f"  {'decoder':<14}{'mean signed':>13}{'mean |err|':>12}{'worst |err|':>13}")
    for key, label in (("sum_lambda", "sum(lambda)"), ("threshold", "threshold ladder"),
                       ("constrained", "count-constrained")):
        a = np.array(frame_err[key])
        print(f"  {label:<14}{a.mean():+13.4f}{np.abs(a).mean():12.4f}"
              f"{np.abs(a).max():13.4f}")
    print("  (sum(lambda) is the count estimator; the threshold ladder is a "
          "localization\n   decoder and its total is not calibrated -- do not read "
          "counts off it)")

    cmx = s["confusion"]
    if cmx.shape[0] >= 3:
        n_true_single, n_true_double = cmx[1].sum(), cmx[2].sum()
        false_doubles = cmx[1, 2:].sum()          # true 1, called 2+
        caught_doubles = cmx[2, 2:].sum()         # true 2, called 2+
        missed_doubles = n_true_double - caught_doubles
        nf = max(len(frame_err["sum_lambda"]), 1)
        net = (false_doubles - missed_doubles) / nf
        print("\n=== multiplicity accounting (this decoder, per frame) ===")
        print(f"  false doubles invented  : {false_doubles / nf:7.1f}")
        print(f"  true doubles caught     : {caught_doubles / nf:7.1f} "
              f"of {n_true_double / nf:.1f}")
        print(f"  net electron error from multiplicity : {net:+.1f} per frame "
              f"({100 * net / max(s['true_total'] / nf, 1):+.2f}% of a frame)")
        print("  (doubles carry only ~2% of all electrons -- a decoder that under-calls "
              "them\n   costs far less than one that invents them)")

    print("\n=== localization: true hits recovered within radius r ===")
    for r in range(4):
        print(f"  r={r} (Chebyshev) : {offsets[r] / max(n_true_hits, 1):.4f}")
    print(f"  --> {(offsets[1] - offsets[0]) / max(n_true_hits, 1):.4f} of true hits are "
          f"found but land exactly one pixel off")

    K = cfg["max_count"] + 1
    cm = s["confusion"]
    labels = [str(i) for i in range(K - 1)] + [f"{K - 1}+"]
    rows = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, rows, out=np.zeros_like(cm), where=rows != 0)
    print("\n=== confusion (rows=true, cols=pred), row-normalized ===")
    print("  true\\pred " + "".join(f"{l:>9}" for l in labels))
    for i, l in enumerate(labels):
        print(f"  {l:>9} " + "".join(f"{norm[i, j]:9.3f}" for j in range(K)))
    print("  support   " + "".join(f"{cm[i].sum():9.0f}" for i in range(K)))

    # --- how much of the one-pixel-off population is irreducible ---
    if amb_r:
        r = np.concatenate(amb_r); won = np.concatenate(amb_won)
        lost = r[~won]
        if lost.size:
            near_tie = float((lost > 0.8).mean())
            print("\n=== localization ambiguity (true hits where a neighbour won) ===")
            print(f"  fraction of all true hits that lost to a neighbour : "
                  f"{1.0 - float(won.mean()):.4f}")
            print(f"  of those, lambda ratio > 0.8 (near-tie, coin flip) : {near_tie:.4f}")
            print(f"  median lambda ratio among losers                   : "
                  f"{float(np.median(lost)):.4f}")
            print("  -> near-ties are entries landing close to a pixel boundary; that "
                  "share of\n     the strict-F1 gap is a resolution limit, not a "
                  "training failure")

    # --- track vs isolated: where do the extra doubles land? ---
    if track_stats:
        agg = {k: np.nanmean([d[k] for d in track_stats])
              for k in ("true_hits_on_track", "true_doubles_on_track",
                        "pred_doubles_on_track", "extra_doubles_on_track")}
        n_true_d = sum(d["n_true_double"] for d in track_stats)
        n_pred_d = sum(d["n_pred_double"] for d in track_stats)
        n_extra_d = sum(d["n_extra_double"] for d in track_stats)
        print("\n=== track (charge-sharing) vs isolated pixels ===")
        print(f"  true hits on a track cluster                : {agg['true_hits_on_track']:.3f}")
        print(f"  true doubles on a track cluster              : {agg['true_doubles_on_track']:.3f}"
              f"  (n={n_true_d})")
        print(f"  PREDICTED doubles on a track cluster         : {agg['pred_doubles_on_track']:.3f}"
              f"  (n={n_pred_d})")
        print(f"  EXTRA doubles (pred but not true) on a track : {agg['extra_doubles_on_track']:.3f}"
              f"  (n={n_extra_d})")
        if not np.isnan(agg["extra_doubles_on_track"]) and not np.isnan(agg["true_doubles_on_track"]):
            if agg["extra_doubles_on_track"] > agg["true_doubles_on_track"] + 0.15:
                print("  -> extra doubles concentrate on track pixels well beyond the true rate: "
                      "consistent with the model mistaking charge-sharing/path energy for a "
                      "second electron.")
            else:
                print("  -> extra doubles are not concentrated on track pixels: the miscalibration "
                      "looks broad/frame-wide rather than tied to track structure (check BatchNorm "
                      "recalibration and the count-loss weight).")

    # --- separability of 1 vs 2 electrons ---
    if sep[1] and sep[2]:
        a = np.concatenate(sep[1])
        b = np.concatenate(sep[2])
        lo = min(a.min(), b.min())
        hi = np.percentile(np.concatenate([a, b]), 99.5)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        bins = np.linspace(lo, hi, 120)
        ax.hist(a, bins=bins, density=True, alpha=0.55, label=f"1 electron (n={len(a)})")
        ax.hist(b, bins=bins, density=True, alpha=0.55, label=f"2 electrons (n={len(b)})")
        ax.set_xlabel("Edep summed over 3x3 around entry pixel")
        ax.set_ylabel("density")
        ax.set_title("1-vs-2 separability (overlap = Bayes floor on multiplicity)")
        ax.legend(); ax.grid(ls="--", alpha=0.3)
        pth = os.path.join(args.out_dir, "separability_1v2.png")
        plt.tight_layout(); plt.savefig(pth, dpi=150, bbox_inches="tight"); plt.close()
        # crude overlap estimate
        h1, _ = np.histogram(a, bins=bins, density=True)
        h2, _ = np.histogram(b, bins=bins, density=True)
        w = bins[1] - bins[0]
        print(f"\nDistribution overlap (1 vs 2 electrons): "
              f"{float(np.minimum(h1, h2).sum() * w):.3f}  -> saved {pth}")

    # --- example frames ---
    r0, r1, c0, c1 = args.crop
    ex_idx = idxs[:args.num_examples]
    fig, axes = plt.subplots(len(ex_idx), 4, figsize=(17, 4.1 * len(ex_idx)))
    if len(ex_idx) == 1:
        axes = axes[None, :]
    with h5py.File(args.h5_path, "r") as f:
        for row, idx in enumerate(ex_idx):
            edep = torch.from_numpy(f["EdepMap"][idx].astype(np.float32)).to(device)
            entry = torch.from_numpy(f["EntryMap"][idx].astype(np.float32)).to(device)
            lam = predict_rate(model, edep, cfg, device)[0, 0]
            dec = decode_counts_constrained(lam, round(float(lam.sum().item()))) \
                if args.decode == "constrained" else \
                decode_counts(lam, cfg["threshold"], cfg["multi_step"], cfg["max_count"])

            e = edep.cpu().numpy()[r0:r1, c0:c1]
            t = entry.cpu().numpy()[r0:r1, c0:c1]
            l = lam.cpu().numpy()[r0:r1, c0:c1]
            d = dec.cpu().numpy()[r0:r1, c0:c1]
            vmax = max(t.max(), d.max(), 1.0)

            print(f"[idx {idx}] true={entry.sum().item():.0f} | "
                  f"sum(lambda)={lam.sum().item():.1f} | "
                  f"{args.decode} decode={dec.sum().item():.0f} | "
                  f"pixels with k>=2: {int((dec >= 2).sum().item())} "
                  f"(true {int((entry >= 2).sum().item())})")

            for c, (img, title, kw) in enumerate([
                (e, "EdepMap (input, raw)", {}),
                (t, f"EntryMap true (frame sum {entry.sum().item():.0f})",
                 dict(vmin=0, vmax=vmax)),
                (l, f"lambda predicted (sum {lam.sum().item():.0f})",
                 dict(vmin=0, vmax=vmax)),
                (d, f"{args.decode} decode (sum {dec.sum().item():.0f})",
                 dict(vmin=0, vmax=vmax)),
            ]):
                im = axes[row, c].imshow(img, cmap="viridis", interpolation="nearest",
                                         aspect="equal", **kw)
                axes[row, c].set_title(f"idx {idx}: {title}" if c == 0 else title,
                                       fontsize=9)
                axes[row, c].axis("off")
                plt.colorbar(im, ax=axes[row, c], fraction=0.046)

    plt.tight_layout()
    pth = os.path.join(args.out_dir, "eval_examples.png")
    plt.savefig(pth, dpi=150, bbox_inches="tight"); plt.close()
    print(f"\nSaved {pth}")

    with open(os.path.join(args.out_dir, "eval_metrics.json"), "w") as f:
        json.dump({k: (v.tolist() if isinstance(v, np.ndarray) else v)
                   for k, v in s.items()}, f, indent=2)


if __name__ == "__main__":
    main()