import os
import math
import time
import json
import argparse
from datetime import timedelta

import numpy as np
import h5py
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, ConcatDataset, Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.amp import autocast, GradScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import EpixDataset
from model import UNet


# ----------------------------------------------------------------------------
# distributed helpers
# ----------------------------------------------------------------------------

class TaggedDataset(Dataset):
    """Wraps EpixDataset so each sample carries the index of the file it came
    from, letting validation metrics be reported per source rather than pooled
    (a dense-regime file and a sparse one have very different achievable
    numbers, and averaging them hides both)."""

    def __init__(self, base, src_id):
        self.base, self.src_id = base, src_id

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        edep, entry = self.base[i]
        return edep, entry, self.src_id


def setup_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        dist.init_process_group(
            backend="nccl", init_method="env://", timeout=timedelta(seconds=600)
        )
        torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank, True
    return 0, 1, 0, False


def is_main(rank):
    return rank == 0


# ----------------------------------------------------------------------------
# splits
# ----------------------------------------------------------------------------

def build_config_splits(n, rows_per_config, val_frac, extrap_frac, row_stride, seed):
    """
    Group-aware split.

    The file is ordered by configuration: rows [c*R, (c+1)*R) all share one
    (thickness, density, beam_energy) point.  Splitting positionally therefore
    splits by physics, not by sample.  Here we choose whole configs.

      extrapolation set : a CONTIGUOUS TAIL of configs (a real out-of-sweep
                          test -- reported, never used for model selection)
      val / train       : a random partition of the remaining configs

    Within a kept config we subsample rows with `row_stride`.
    """
    n_configs = n // rows_per_config
    if n_configs * rows_per_config != n:
        print(f"[warn] n={n} is not a multiple of rows_per_config={rows_per_config}; "
              f"trailing {n - n_configs * rows_per_config} rows will be dropped.")

    n_extrap = int(round(extrap_frac * n_configs))
    extrap_cfg = np.arange(n_configs - n_extrap, n_configs) if n_extrap > 0 else np.array([], int)

    pool = np.arange(0, n_configs - n_extrap)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(pool)
    n_val = max(1, int(round(val_frac * len(pool))))
    val_cfg = np.sort(perm[:n_val])
    train_cfg = np.sort(perm[n_val:])

    offsets = np.arange(0, rows_per_config, row_stride)

    def rows_for(cfgs):
        if len(cfgs) == 0:
            return np.array([], dtype=np.int64)
        return np.sort((cfgs[:, None] * rows_per_config + offsets[None, :]).ravel())

    return rows_for(train_cfg), rows_for(val_cfg), rows_for(extrap_cfg), \
           dict(n_configs=n_configs, n_train_cfg=len(train_cfg),
                n_val_cfg=len(val_cfg), n_extrap_cfg=len(extrap_cfg))


# ----------------------------------------------------------------------------
# dataset statistics
# ----------------------------------------------------------------------------

def compute_edep_scale(h5_path, stride, batch_size=100):
    """
    Mean energy deposited per electron = sum(EdepMap) / sum(EntryMap).

    Dividing the input by this puts a single electron at ~1.0, which keeps the
    deposition-to-count relationship linear and makes multiplicity roughly
    readable off amplitude.  (Zero-mean standardization would destroy that.)
    """
    total_edep, total_e = 0.0, 0.0
    with h5py.File(h5_path, "r") as f:
        n = f["EdepMap"].shape[0]
        idx = list(range(0, n, stride))
        for s in range(0, len(idx), batch_size):
            pos = idx[s:s + batch_size]
            total_edep += float(f["EdepMap"][pos].astype(np.float64).sum())
            total_e += float(f["EntryMap"][pos].astype(np.float64).sum())
    if total_e <= 0:
        return 1.0
    return total_edep / total_e


def compute_count_histogram(h5_path, max_count, stride, batch_size=100):
    """Pixel counts per clamped true class, over a strided sweep of the file."""
    counts = np.zeros(max_count + 1, dtype=np.int64)
    with h5py.File(h5_path, "r") as f:
        n = f["EntryMap"].shape[0]
        idx = list(range(0, n, stride))
        for s in range(0, len(idx), batch_size):
            pos = idx[s:s + batch_size]
            batch = np.clip(f["EntryMap"][pos].astype(np.int64), 0, max_count)
            counts += np.bincount(batch.ravel(), minlength=max_count + 1)
    return counts


def make_class_weights(counts, alpha):
    """
    Smooth power weighting: w_k = (freq_0 / freq_k) ** alpha, anchored so the
    background class has weight 1.  alpha=0 -> uniform (no weighting),
    alpha=1 -> full inverse frequency.  No clipping anywhere, so the strict
    ordering w_0 < w_1 < w_2 < ... always survives.

    Classes with zero observed pixels get weight 0 rather than an enormous
    weight from a 1/(freq + eps) saturation.

    NOTE: any nonzero alpha biases the Poisson minimizer away from E[k|x]
    (it becomes E[w(k)k]/E[w(k)]), which inflates lambda wherever a rare high
    count is even slightly plausible.  Prefer alpha=0 and tune the decode
    thresholds instead.
    """
    if alpha <= 0:
        return None
    counts = np.asarray(counts, dtype=np.float64)
    freq = counts / max(counts.sum(), 1.0)
    w = np.ones_like(freq)
    nz = counts > 0
    w[nz] = (freq[0] / np.maximum(freq[nz], 1e-15)) ** alpha
    w[~nz] = 0.0
    return torch.tensor(w, dtype=torch.float32)


# ----------------------------------------------------------------------------
# loss
# ----------------------------------------------------------------------------

def frame_count_loss(lam, target):
    """
    Relative per-frame count error, |sum(lam) - N| / N, averaged over frames.

    Pixel-mean Poisson NLL is dominated by dense frames -- a 4700-electron
    frame carries ~25x the signal pixels of a 190-electron one, so the gradient
    barely notices sparse frames and the model inherits a density-dependent
    bias.  Dividing by N makes each frame contribute equally regardless of
    where it sits in the 0-6000 electron range, which is the scale-free version
    of the per-density reweighting that fixed class weights cannot express.
    """
    fl = lam.sum(dim=(1, 2, 3))
    ft = target.sum(dim=(1, 2, 3)).clamp_min(1.0)
    return ((fl - ft).abs() / ft).mean()


def poisson_nll_lograte(z, target, weight_map=None, z_min=-20.0, z_max=12.0):
    """
    Poisson NLL with a log-rate input: -log p = exp(z) - k*z  (+ log k!, which
    is constant in z and dropped).  Always fp32.  No epsilon, no log of a
    possibly-zero activation.
    """
    z = z.float().clamp(z_min, z_max)
    target = target.float()
    elem = torch.exp(z) - target * z
    if weight_map is None:
        return elem.mean()
    wm = weight_map.float()
    return (elem * wm).sum() / wm.sum().clamp_min(1.0)


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------

def decode_counts(lam, t1, step, max_count):
    """
    Integer per-pixel counts = number of thresholds exceeded, with thresholds
    t1, t1+step, t1+2*step, ...  Replaces round(), which had a hard-wired
    (0.5, 1.5, 2.5) ladder that a calibrated conditional mean rarely reaches.
    """
    pred = torch.zeros_like(lam)
    for k in range(max_count + 1):
        pred = pred + (lam >= (t1 + k * step)).float()
    return pred


def decode_counts_constrained(lam, n_total, tol=1e-4, max_iter=60):
    """
    MAP integer assignment of exactly `n_total` electrons across pixels, given
    independent Poisson priors with rates lam.

    Maximizing sum_i [k_i log lam_i - log k_i!] subject to sum_i k_i = N.  The
    marginal gain of the (k+1)-th electron at pixel i is log(lam_i / (k+1)),
    which decreases in k, so greedy is exactly optimal.  Taking the N largest
    gains is equivalent to a single water level tau:

        k_i = floor(lam_i / tau),   tau chosen so that sum_i k_i = N

    Two properties the threshold ladder does not have:
      - the total is exact by construction, so it inherits the (nearly
        unbiased) sum(lambda) rather than re-deriving a count from a cut that
        was tuned for F1;
      - multiplicity falls out for free.  lam_i >= 2*tau gives k=2 with no
        separate 1.36-style ladder, which is unreachable when the 1:2 prior
        odds are ~67:1.
    """
    n_total = int(round(float(n_total)))
    if n_total <= 0:
        return torch.zeros_like(lam)
    lo, hi = 1e-8, float(lam.max().item()) + 1e-8
    if hi <= lo:
        return torch.zeros_like(lam)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        k = torch.floor(lam / mid).sum()
        if k > n_total:
            lo = mid          # too many electrons -> raise the water level
        else:
            hi = mid
        if hi - lo < tol * hi:
            break
    return torch.floor(lam / hi)


class CountMetrics:
    """
    Streaming metrics over a validation pass.

    Accumulates a histogram of lambda jointly with hit/no-hit truth, so a full
    detection-threshold sweep can be done at the end of the epoch without
    storing per-pixel predictions.

    Also accumulates 3x3-tolerant detection counts at a fixed threshold: a true
    hit counts as recovered if any predicted hit falls within one pixel, and
    vice versa.  With ~97k class-1 false negatives against ~110k background
    false positives in the old run, a large share of "misses" are almost
    certainly one-pixel offsets, and the strict metric charges those twice.
    (This is a dilation-based proxy, not a strict one-to-one matching, so it
    is slightly optimistic in dense clusters -- fine as a relative diagnostic.)
    """

    def __init__(self, thresholds, max_count, tol_threshold, multi_step, device):
        self.edges = torch.as_tensor(thresholds, dtype=torch.float32, device=device)
        self.nT = len(thresholds)
        self.K = max_count + 1
        self.tol_threshold = tol_threshold
        self.multi_step = multi_step
        self.device = device

        z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=device)
        self.hist_all = z(self.nT + 1)
        self.hist_hit = z(self.nT + 1)
        self.cm = z(self.K * self.K)
        self.scalars = z(13)
        # 0 pred_sum  1 true_sum  2 n_pix  3 n_correct
        # 4 tol_true_matched 5 n_true_hit 6 tol_pred_matched 7 n_pred_hit
        # 8 loss_sum
        # 9 sum |frame rel err|  10 sum frame rel err  11 n_frames
        # 12 sum of thresholded-decode electrons (to expose the decode's own bias)
        self.n_batches = 0

    @torch.no_grad()
    def update(self, lam, target, loss_value):
        lam = lam.float()
        target = target.float()
        hit_true = target >= 1.0
        hit_pred = lam >= self.tol_threshold

        b = torch.bucketize(lam.flatten(), self.edges, right=True)
        self.hist_all += torch.bincount(b, minlength=self.nT + 1).to(torch.float64)
        self.hist_hit += torch.bincount(b[hit_true.flatten()],
                                        minlength=self.nT + 1).to(torch.float64)

        self.scalars[0] += lam.sum().double()
        self.scalars[1] += target.sum().double()
        self.scalars[2] += target.numel()

        pred_int = decode_counts(lam, self.tol_threshold, self.multi_step, self.K - 1)
        self.scalars[3] += (pred_int == target).sum().double()

        t_c = target.clamp(0, self.K - 1).long()
        p_c = pred_int.clamp(0, self.K - 1).long()
        self.cm += torch.bincount((t_c * self.K + p_c).flatten(),
                                  minlength=self.K * self.K).to(torch.float64)

        dil_true = F.max_pool2d(hit_true.float(), 3, 1, 1) > 0
        dil_pred = F.max_pool2d(hit_pred.float(), 3, 1, 1) > 0
        self.scalars[4] += (hit_true & dil_pred).sum().double()
        self.scalars[5] += hit_true.sum().double()
        self.scalars[6] += (hit_pred & dil_true).sum().double()
        self.scalars[7] += hit_pred.sum().double()
        self.scalars[8] += float(loss_value)

        # per-frame count error: the pooled bias can be ~0 while individual
        # frames are badly off in opposite directions
        fl = lam.sum(dim=(1, 2, 3)).double()
        ft = target.sum(dim=(1, 2, 3)).double().clamp_min(1.0)
        rel = (fl - ft) / ft
        self.scalars[9] += rel.abs().sum()
        self.scalars[10] += rel.sum()
        self.scalars[11] += lam.shape[0]
        self.scalars[12] += pred_int.sum().double()
        self.n_batches += 1

    def all_reduce(self):
        if dist.is_available() and dist.is_initialized():
            nb = torch.tensor([self.n_batches], dtype=torch.float64, device=self.device)
            for t in (self.hist_all, self.hist_hit, self.cm, self.scalars, nb):
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
            self.n_batches = float(nb.item())

    def sweep(self):
        """Best strict detection F1 over the threshold grid, and its threshold."""
        suffix_all = torch.flip(torch.cumsum(torch.flip(self.hist_all, [0]), 0), [0])
        suffix_hit = torch.flip(torch.cumsum(torch.flip(self.hist_hit, [0]), 0), [0])
        tp = suffix_hit[1:]                       # threshold edges[i] -> bins >= i+1
        n_pred = suffix_all[1:]
        n_true = self.hist_hit.sum()
        fp = n_pred - tp
        fn = n_true - tp
        f1 = 2 * tp / (2 * tp + fp + fn).clamp_min(1.0)
        i = int(torch.argmax(f1).item())
        return float(f1[i].item()), float(self.edges[i].item())

    def summary(self):
        s = self.scalars
        pred_sum, true_sum, n_pix, n_correct = (float(s[j].item()) for j in range(4))
        tm, n_true_hit, pm, n_pred_hit = (float(s[j].item()) for j in range(4, 8))
        loss = float(s[8].item()) / max(self.n_batches, 1)

        tol_recall = tm / max(n_true_hit, 1.0)
        tol_prec = pm / max(n_pred_hit, 1.0)
        tol_f1 = 0.0 if (tol_recall + tol_prec) == 0 else \
            2 * tol_recall * tol_prec / (tol_recall + tol_prec)

        strict_f1, best_t = self.sweep()
        cm = self.cm.reshape(self.K, self.K).cpu().numpy()
        n_frames = max(float(s[11].item()), 1.0)
        decoded_total = float(s[12].item())

        return dict(
            loss=loss,
            count_bias=(pred_sum - true_sum) / max(true_sum, 1.0),
            frame_abs_rel_err=float(s[9].item()) / n_frames,
            frame_signed_rel_err=float(s[10].item()) / n_frames,
            decode_bias=(decoded_total - true_sum) / max(true_sum, 1.0),
            pred_total=pred_sum,
            true_total=true_sum,
            pixel_acc=n_correct / max(n_pix, 1.0),
            pixel_acc_floor=1.0 - n_true_hit / max(n_pix, 1.0),
            tol_recall=tol_recall,
            tol_precision=tol_prec,
            tol_f1=tol_f1,
            strict_f1=strict_f1,
            best_threshold=best_t,
            confusion=cm,
        )


def format_confusion(cm):
    K = cm.shape[0]
    labels = [str(i) for i in range(K - 1)] + [f"{K - 1}+"]
    rows = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, rows, out=np.zeros_like(cm), where=rows != 0)
    out = ["  confusion (rows=true, cols=pred), row-normalized",
           "  true\\pred " + "".join(f"{l:>9}" for l in labels)]
    for i, l in enumerate(labels):
        out.append(f"  {l:>9} " + "".join(f"{norm[i, j]:9.3f}" for j in range(K)))
    prec = []
    for j, l in enumerate(labels):
        denom = cm[:, j].sum()
        prec.append(f"{l}={(cm[j, j] / denom if denom > 0 else float('nan')):.3f}")
    out.append("  per-class precision: " + "  ".join(prec))
    return "\n".join(out)


# ----------------------------------------------------------------------------
# eval pass
# ----------------------------------------------------------------------------

@torch.no_grad()
def run_eval(model, loader, weight_tensor, max_count, thresholds,
             tol_threshold, multi_step, device, use_amp):
    model.eval()
    m = CountMetrics(thresholds, max_count, tol_threshold, multi_step, device)
    for batch in loader:
        edep, entry = batch[0], batch[1]
        edep = edep.to(device, non_blocking=True)
        entry = entry.to(device, non_blocking=True)
        with autocast('cuda', enabled=use_amp):
            z = model(edep)
        wm = None
        if weight_tensor is not None:
            wm = weight_tensor[entry.long().clamp(0, max_count)]
        loss = poisson_nll_lograte(z, entry, wm)
        lam = torch.exp(z.float().clamp(-20.0, 12.0))
        m.update(lam, entry, loss.item())
    m.all_reduce()
    return m.summary()


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--h5_path", nargs="+", required=True,
                   help="One or more HDF5 files. Each is split by config "
                        "independently, then concatenated, so a dense-regime file "
                        "can be mixed in without leaking across the split.")
    p.add_argument("--dataset_repeat", type=int, nargs="+", default=None,
                   help="Per-file oversampling factor for TRAINING rows only "
                        "(e.g. 1 4 to see the dense file 4x per epoch). "
                        "Validation is never oversampled.")
    p.add_argument("--out_dir", default="./runs/unet_epix")

    # optimization
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=32, help="per-GPU")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min_lr_frac", type=float, default=0.01)
    p.add_argument("--warmup_frac", type=float, default=0.03)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--base_ch", type=int, default=32)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--sync_bn", action="store_true",
                   help="Only useful at small per-GPU batch sizes; costs a sync per BN layer.")

    # data layout / splits
    p.add_argument("--rows_per_config", type=int, nargs="+", default=[540],
                   help="Rows sharing one (thickness, density, beam_energy) point. "
                        "One value, or one per --h5_path.")
    p.add_argument("--row_stride", type=int, default=40,
                   help="Subsample rows within each kept config.")
    p.add_argument("--val_frac", type=float, default=0.10, help="fraction of CONFIGS")
    p.add_argument("--extrap_frac", type=float, default=0.05,
                   help="Contiguous tail of configs held out as an out-of-sweep "
                        "test. Reported only; never used for model selection.")
    p.add_argument("--split_seed", type=int, default=42)
    p.add_argument("--limit_train_samples", type=int, default=None)

    # normalization / target handling
    p.add_argument("--edep_scale", type=float, default=None,
                   help="Divide input by this. Default: mean Edep per electron.")
    p.add_argument("--stats_stride", type=int, default=540)
    p.add_argument("--max_count", type=int, default=3,
                   help="Counts above this are bucketed for metrics/weighting only; "
                        "the regression target is never clamped.")

    # loss weighting
    p.add_argument("--weight_alpha", type=float, default=0.0,
                   help="0 = unweighted (recommended). See make_class_weights.")
    p.add_argument("--count_loss_weight", type=float, default=0.0,
                   help="Weight on the per-frame relative count term. Unlike class "
                        "weights this does not bias the Poisson minimizer away from "
                        "E[k|x]; it only equalizes frames across the density range.")

    # decode
    p.add_argument("--init_threshold", type=float, default=0.5)
    p.add_argument("--multi_step", type=float, default=2.0,
                   help="Spacing of the 2nd/3rd/... count thresholds above the first.")
    p.add_argument("--tune_threshold", dest="tune_threshold", action="store_true", default=True,
                   help="Re-tune the detection threshold each epoch from the val sweep.")
    p.add_argument("--fixed_threshold", dest="tune_threshold", action="store_false",
                   help="Keep --init_threshold fixed instead of tuning it.")
    p.add_argument("--select_on", default="tol_f1",
                   choices=["tol_f1", "strict_f1", "abs_count_bias",
                            "frame_abs_rel_err", "loss"])
    p.add_argument("--eval_extrap_every", type=int, default=10)

    args = p.parse_args()

    rank, world_size, local_rank, distributed = setup_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and device.type == "cuda"

    if is_main(rank):
        os.makedirs(args.out_dir, exist_ok=True)
        print(f"World size: {world_size} | Distributed: {distributed} | AMP: {use_amp}")
        if device.type == "cuda":
            print(torch.cuda.get_device_name(local_rank))

    # --- per-file stats on rank 0, broadcast ---
    paths = list(args.h5_path)
    rpc = args.rows_per_config
    if len(rpc) == 1:
        rpc = rpc * len(paths)
    assert len(rpc) == len(paths), "--rows_per_config must have 1 value or one per --h5_path"
    repeats = args.dataset_repeat or [1] * len(paths)
    assert len(repeats) == len(paths), "--dataset_repeat must have one value per --h5_path"

    if rank == 0:
        per_file, counts = [], np.zeros(args.max_count + 1, dtype=np.int64)
        tot_edep, tot_e = 0.0, 0.0
        for pth in paths:
            sc = compute_edep_scale(pth, args.stats_stride)
            c = compute_count_histogram(pth, args.max_count, args.stats_stride)
            with h5py.File(pth, "r") as f:
                nr = int(f["EdepMap"].shape[0])
            n_e = float(sum(k * v for k, v in enumerate(c)))
            tot_edep += sc * n_e
            tot_e += n_e
            counts += c
            per_file.append(dict(path=pth, n_rows=nr, scale=float(sc), counts=c.tolist()))
            print(f"{os.path.basename(pth)}: rows={nr}  edep/electron={sc:.6g}  "
                  f"class counts={c.tolist()}  occupancy={n_e / max(c.sum(), 1):.5f}")

        # one physical scale across files; they should agree
        scale = args.edep_scale if args.edep_scale is not None else tot_edep / max(tot_e, 1.0)
        scales = [d["scale"] for d in per_file]
        if len(scales) > 1 and (max(scales) - min(scales)) / max(scales) > 0.05:
            print(f"[warn] per-file edep/electron differs by >5% ({scales}). That is a "
                  f"physical constant -- check the sims used the same units and "
                  f"deposition model before pooling them.")

        cw = make_class_weights(counts, args.weight_alpha)
        print(f"Pooled edep scale: {scale:.6g}")
        print(f"Pooled class pixel counts (clamped at {args.max_count}): {counts.tolist()}")
        print(f"Class weights: {'none (alpha=0)' if cw is None else cw.tolist()}")
        payload = dict(scale=float(scale), counts=counts.tolist(), per_file=per_file,
                       class_weights=None if cw is None else cw.tolist())
    else:
        payload = None

    if distributed:
        box = [payload]
        dist.broadcast_object_list(box, src=0)
        payload = box[0]

    scale = payload["scale"]
    class_weights = None if payload["class_weights"] is None else \
        torch.tensor(payload["class_weights"], dtype=torch.float32)

    # --- per-file config-grouped splits, then concatenate ---
    # dataset.py applies (x - mean) / (std + 1e-8); mean=0 + std=scale is a pure divide
    stats = (0.0, scale)
    rng = np.random.default_rng(args.split_seed + 1)
    train_parts, val_parts, extrap_parts, split_record = [], [], [], []

    for si, (pth, R, rep) in enumerate(zip(paths, rpc, repeats)):
        n_rows = payload["per_file"][si]["n_rows"]
        tr, va, ex, info = build_config_splits(
            n_rows, R, args.val_frac, args.extrap_frac, args.row_stride, args.split_seed)
        if args.limit_train_samples:
            per = max(1, args.limit_train_samples // len(paths))
            if len(tr) > per:
                tr = np.sort(tr[rng.choice(len(tr), size=per, replace=False)])
        if rep > 1:
            tr = np.sort(np.tile(tr, rep))     # oversample the training rows only

        train_parts.append(TaggedDataset(EpixDataset(pth, indices=tr, edep_stats=stats), si))
        val_parts.append((os.path.basename(pth),
                          TaggedDataset(EpixDataset(pth, indices=va, edep_stats=stats), si)))
        if len(ex):
            extrap_parts.append(TaggedDataset(EpixDataset(pth, indices=ex, edep_stats=stats), si))
        split_record.append(dict(path=pth, rows_per_config=R, row_stride=args.row_stride,
                                 val_frac=args.val_frac, extrap_frac=args.extrap_frac,
                                 split_seed=args.split_seed, repeat=rep))
        if is_main(rank):
            print(f"{os.path.basename(pth)}: configs {info['n_configs']} -> "
                  f"{info['n_train_cfg']}/{info['n_val_cfg']}/{info['n_extrap_cfg']} "
                  f"(train/val/extrap) | rows {len(tr)}/{len(va)}/{len(ex)}"
                  + (f"  [train x{rep}]" if rep > 1 else ""))

    train_ds = ConcatDataset(train_parts) if len(train_parts) > 1 else train_parts[0]
    extrap_ds = (ConcatDataset(extrap_parts) if len(extrap_parts) > 1
                 else (extrap_parts[0] if extrap_parts else None))

    def make_loader(ds, shuffle, workers, drop_last=False):
        sampler = DistributedSampler(ds, world_size, rank, shuffle=shuffle,
                                     drop_last=drop_last) if distributed else None
        return DataLoader(ds, batch_size=args.batch_size,
                          shuffle=(shuffle and not distributed), sampler=sampler,
                          num_workers=workers, pin_memory=True,
                          persistent_workers=(workers > 0), drop_last=drop_last), sampler

    train_loader, train_sampler = make_loader(train_ds, True, args.num_workers, drop_last=True)
    vw = max(1, args.num_workers // 2)
    val_loaders = [(name, make_loader(ds, False, vw)[0]) for name, ds in val_parts]
    extrap_loader = make_loader(extrap_ds, False, max(1, args.num_workers // 4))[0] \
        if extrap_ds is not None else None

    # --- model: identity head, exp() applied in the loss ---
    model = UNet(base_ch=args.base_ch, out_activation="identity").to(device)

    # bias the output head toward the background rate so training doesn't start
    # by having to climb out of exp(0)=1 electrons on every pixel
    total_px = sum(payload["counts"])
    lam0 = max(sum(k * c for k, c in enumerate(payload["counts"])) / max(total_px, 1), 1e-4)
    with torch.no_grad():
        model.out_conv.bias.fill_(math.log(lam0))
    if is_main(rank):
        print(f"Output bias initialized to log(lambda0) = log({lam0:.6g})")

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if distributed:
        if args.sync_bn:
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(args.warmup_frac * total_steps))

    def lr_fn(step):
        if step < warmup_steps:
            return step / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cos = 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
        return args.min_lr_frac + (1.0 - args.min_lr_frac) * cos

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
    scaler = GradScaler('cuda', enabled=use_amp)

    weight_tensor = class_weights.to(device) if class_weights is not None else None
    thresholds = np.concatenate([
        np.linspace(0.02, 1.00, 50), np.linspace(1.05, 2.50, 30)
    ]).astype(np.float32)

    history = {k: [] for k in
               ["train_loss", "val_loss", "count_bias", "frame_abs_rel_err",
                "decode_bias", "tol_f1", "strict_f1", "threshold", "pixel_acc", "lr"]}
    tol_threshold = args.init_threshold
    best_score = -float("inf")
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        if distributed:
            train_sampler.set_epoch(epoch)
        model.train()
        t0 = time.time()
        running = torch.zeros(1, device=device)
        nb = 0

        for batch in train_loader:
            edep, entry = batch[0], batch[1]
            edep = edep.to(device, non_blocking=True)
            entry = entry.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast('cuda', enabled=use_amp):
                z = model(edep)
            # loss deliberately outside autocast: fp32 exp/log-rate arithmetic
            wm = weight_tensor[entry.long().clamp(0, args.max_count)] \
                if weight_tensor is not None else None
            loss = poisson_nll_lograte(z, entry, wm)
            if args.count_loss_weight > 0:
                lam = torch.exp(z.float().clamp(-20.0, 12.0))
                loss = loss + args.count_loss_weight * frame_count_loss(lam, entry)

            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running += loss.detach()
            nb += 1

        if distributed:
            dist.all_reduce(running, op=dist.ReduceOp.SUM)
            nbt = torch.tensor([nb], device=device, dtype=torch.float32)
            dist.all_reduce(nbt, op=dist.ReduceOp.SUM)
            train_loss = (running / nbt).item()
        else:
            train_loss = (running / max(1, nb)).item()

        per_src = [(name, run_eval(model, ld, weight_tensor, args.max_count, thresholds,
                                   tol_threshold, args.multi_step, device, use_amp))
                   for name, ld in val_loaders]
        # pooled scalar for selection = unweighted mean over sources, so a small
        # dense-regime file is not drowned out by a large sparse one
        val = {k: float(np.mean([v[k] for _, v in per_src]))
               for k in per_src[0][1] if k != "confusion"}
        val["confusion"] = sum(v["confusion"] for _, v in per_src)
        if args.tune_threshold:
            tol_threshold = val["best_threshold"]

        score = {
            "tol_f1": val["tol_f1"],
            "strict_f1": val["strict_f1"],
            "abs_count_bias": -abs(val["count_bias"]),
            "frame_abs_rel_err": -val["frame_abs_rel_err"],
            "loss": -val["loss"],
        }[args.select_on]

        dt = time.time() - t0
        if is_main(rank):
            print(f"Epoch {epoch:4d}/{args.epochs} | train={train_loss:.5f} "
                  f"val={val['loss']:.5f} | bias(sum-lam)={val['count_bias']:+.4f} "
                  f"per-frame|err|={val['frame_abs_rel_err']:.4f} "
                  f"bias(decoded)={val['decode_bias']:+.4f} "
                  f"| tolF1={val['tol_f1']:.4f} (P={val['tol_precision']:.3f} "
                  f"R={val['tol_recall']:.3f}) | strictF1={val['strict_f1']:.4f} "
                  f"@t={val['best_threshold']:.3f} | "
                  f"lr={scheduler.get_last_lr()[0]:.2e} | {dt:.1f}s")
            if len(per_src) > 1:
                for name, v in per_src:
                    print(f"    {name}: bias={v['count_bias']:+.4f} "
                          f"per-frame|err|={v['frame_abs_rel_err']:.4f} "
                          f"tolF1={v['tol_f1']:.4f} strictF1={v['strict_f1']:.4f}")

            for k, v in [("train_loss", train_loss), ("val_loss", val["loss"]),
                         ("count_bias", val["count_bias"]),
                         ("frame_abs_rel_err", val["frame_abs_rel_err"]),
                         ("decode_bias", val["decode_bias"]), ("tol_f1", val["tol_f1"]),
                         ("strict_f1", val["strict_f1"]),
                         ("threshold", val["best_threshold"]),
                         ("pixel_acc", val["pixel_acc"]),
                         ("lr", scheduler.get_last_lr()[0])]:
                history[k].append(v)

            if score > best_score:
                best_score, best_epoch = score, epoch
                torch.save({
                    "epoch": epoch,
                    "model_state": (model.module if distributed else model).state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "edep_scale": scale,
                    "out_activation": "identity",
                    "rate_parameterization": "log",   # lambda = exp(model(x))
                    "base_ch": args.base_ch,
                    "max_count": args.max_count,
                    "threshold": val["best_threshold"],
                    "multi_step": args.multi_step,
                    "select_on": args.select_on,
                    "val_metrics": {k: v for k, v in val.items() if k != "confusion"},
                    # everything needed to reconstruct the exact val split at eval time
                    "h5_paths": paths,
                    "split": split_record,
                }, os.path.join(args.out_dir, "best_model.pt"))
                print("  " + format_confusion(val["confusion"]))

        if extrap_loader is not None and epoch % args.eval_extrap_every == 0:
            ex = run_eval(model, extrap_loader, weight_tensor, args.max_count, thresholds,
                          tol_threshold, args.multi_step, device, use_amp)
            if is_main(rank):
                print(f"  [extrapolation, out-of-sweep configs] "
                      f"count_bias={ex['count_bias']:+.4f} tolF1={ex['tol_f1']:.4f} "
                      f"strictF1={ex['strict_f1']:.4f}  <- reported only, not selected on")

        if distributed:
            dist.barrier()

    # --- final artifacts ---
    if is_main(rank):
        torch.save({
            "epoch": args.epochs,
            "model_state": (model.module if distributed else model).state_dict(),
            "edep_scale": scale, "out_activation": "identity",
            "rate_parameterization": "log", "base_ch": args.base_ch,
            "max_count": args.max_count, "threshold": tol_threshold,
            "multi_step": args.multi_step,
            "h5_paths": paths, "split": split_record,
        }, os.path.join(args.out_dir, "final_model.pt"))

        with open(os.path.join(args.out_dir, "history.json"), "w") as f:
            json.dump({**history, "best_epoch": best_epoch,
                       "best_score": best_score, "select_on": args.select_on,
                       "args": vars(args)}, f, indent=2)

        ep = range(1, len(history["train_loss"]) + 1)
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
        ax[0].plot(ep, history["train_loss"], label="train")
        ax[0].plot(ep, history["val_loss"], label="val")
        ax[0].set_xlabel("epoch"); ax[0].set_ylabel("Poisson NLL"); ax[0].set_yscale("log")
        ax[0].legend(); ax[0].grid(ls="--", alpha=0.4)

        ax[1].plot(ep, history["tol_f1"], label="tolerant F1 (±1 px)")
        ax[1].plot(ep, history["strict_f1"], label="strict F1")
        ax[1].set_xlabel("epoch"); ax[1].set_ylabel("detection F1")
        ax[1].legend(); ax[1].grid(ls="--", alpha=0.4)

        ax[2].axhline(0.0, color="k", lw=0.8)
        ax[2].plot(ep, history["count_bias"], color="tab:red", label="pooled bias, sum(lambda)")
        ax[2].plot(ep, history["decode_bias"], color="tab:orange", label="pooled bias, decoded")
        ax[2].plot(ep, history["frame_abs_rel_err"], color="tab:blue",
                   label="per-frame mean |rel err|")
        ax[2].legend(fontsize=8)
        ax[2].set_xlabel("epoch"); ax[2].set_ylabel("fractional count error")
        ax[2].grid(ls="--", alpha=0.4)

        plt.suptitle(f"U-Net Poisson rate regression ({world_size} GPU) — "
                     f"best epoch {best_epoch} on {args.select_on}")
        plt.tight_layout()
        out = os.path.join(args.out_dir, "training_curves.png")
        plt.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Saved curves to {out}")

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()