import h5py
import torch
import numpy as np
from torch.utils.data import Dataset

class EpixDataset(Dataset):
    """
    Lazily reads EdepMap -> EntryMap pairs from an HDF5 file.
    Opens the h5py.File handle per-worker (h5py.File is not fork-safe
    to share across DataLoader workers).
    """
    def __init__(self, h5_path, indices=None, edep_stats=None):
        self.h5_path = h5_path
        self._file = None  # opened lazily in each worker process

        with h5py.File(h5_path, "r") as f:
            n_total = f["EdepMap"].shape[0]

        self.indices = np.arange(n_total) if indices is None else np.asarray(indices)

        # Normalization stats for EdepMap (compute once, see compute_stats.py below)
        # edep_stats = (mean, std)
        self.edep_mean, self.edep_std = edep_stats if edep_stats else (0.0, 1.0)

    def _lazy_open(self):
        if self._file is None:
            self._file = h5py.File(self.h5_path, "r", swmr=True)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        self._lazy_open()
        i = int(self.indices[idx])

        edep = self._file["EdepMap"][i].astype(np.float32)
        entry = self._file["EntryMap"][i].astype(np.float32)

        edep = (edep - self.edep_mean) / (self.edep_std + 1e-8)

        edep = torch.from_numpy(edep).unsqueeze(0)   # (1, 384, 352)
        entry = torch.from_numpy(entry).unsqueeze(0) # (1, 384, 352)
        return edep, entry