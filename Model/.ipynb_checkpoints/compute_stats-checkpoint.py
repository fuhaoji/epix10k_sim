import h5py, numpy as np

def compute_edep_stats(h5_path, n_sample=20000, seed=0):
    rng = np.random.default_rng(seed)
    with h5py.File(h5_path, "r") as f:
        n = f["EdepMap"].shape[0]
        idx = np.sort(rng.choice(n, size=min(n_sample, n), replace=False))
        vals = f["EdepMap"][idx]  # fancy-index read
    return float(vals.mean()), float(vals.std())

if __name__ == "__main__":
    mean, std = compute_edep_stats("/sdf/scratch/lcls/ds/ued/ued1015999/scratch/dhruv/data/epix_sim_dataset.h5")
    print(f"EdepMap mean={mean:.6f} std={std:.6f}")