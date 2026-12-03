
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "normalized"


def get_feature_mask():

    with np.load(
        DATA_DIR / "global_scaler.npz",
        allow_pickle=False
    ) as scaler:

        constant_mask = scaler["constant_mask"]

    return ~constant_mask


def get_input_dim():

    return int(get_feature_mask().sum())


def load_partition(
    partition_name,
    batch_size=1024,
    shuffle=False
):

    file_path = DATA_DIR / f"{partition_name}.npz"

    if not file_path.exists():

        raise FileNotFoundError(
            f"Partition introuvable : {file_path}"
        )

    with np.load(
        file_path,
        allow_pickle=False
    ) as data:

        X = data["X"]
        y = data["y"]

    # Exclusion des 10 caracteristiques constantes

    feature_mask = get_feature_mask()

    X = np.ascontiguousarray(
        X[:, feature_mask],
        dtype=np.float32
    )

    y = np.asarray(
        y,
        dtype=np.int64
    )

    assert np.isfinite(X).all()
    assert len(X) == len(y)

    # Conversion en tenseurs PyTorch

    X_tensor = torch.from_numpy(X)
    y_tensor = torch.from_numpy(y)

    dataset = TensorDataset(
        X_tensor,
        y_tensor
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    return loader
