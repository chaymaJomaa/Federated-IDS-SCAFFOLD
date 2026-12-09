
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import (
    TensorDataset,
    DataLoader,
    WeightedRandomSampler
)


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "normalized_v2"

NUM_CLASSES = 3

SAMPLING_ALPHA = 0.5


# =========================================================
# 2. SELECTION DES CARACTERISTIQUES
# =========================================================

def get_feature_mask():

    with np.load(
        DATA_DIR / "global_scaler.npz",
        allow_pickle=False
    ) as scaler:

        constant_mask = scaler["constant_mask"]

    return ~constant_mask


def get_input_dim():

    return int(get_feature_mask().sum())


def get_feature_names():

    with np.load(
        DATA_DIR / "global_scaler.npz",
        allow_pickle=False
    ) as scaler:

        names = scaler["feature_names"]

        mask = ~scaler["constant_mask"]

    return names[mask].tolist()


# =========================================================
# 3. CHARGEMENT DES POIDS DES CLASSES
# =========================================================

def get_class_weights(device="cpu"):

    weights = np.load(
        DATA_DIR / "class_weights.npy",
        allow_pickle=False
    )

    assert weights.shape == (NUM_CLASSES,)
    assert np.isfinite(weights).all()
    assert np.all(weights > 0)

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=device
    )


# =========================================================
# 4. ECHANTILLONNAGE PONDERE
# =========================================================

def create_weighted_sampler(
    labels,
    alpha=SAMPLING_ALPHA,
    seed=42
):

    labels = np.asarray(
        labels,
        dtype=np.int64
    )

    counts = np.bincount(
        labels,
        minlength=NUM_CLASSES
    )

    assert np.all(counts > 0)

    if not 0 <= alpha <= 1:
        raise ValueError("Alpha invalide.")

    class_sampling_weights = (
        counts.astype(np.float64) ** (-alpha)
    )

    sample_weights = (
        class_sampling_weights[labels]
    )

    assert np.isfinite(sample_weights).all()
    assert np.all(sample_weights > 0)

    generator = torch.Generator()
    generator.manual_seed(seed)

    sampler = WeightedRandomSampler(

        weights=torch.from_numpy(
            sample_weights
        ).double(),

        num_samples=len(labels),

        replacement=True,

        generator=generator

    )

    return sampler


# =========================================================
# 5. CHARGEMENT DES PARTITIONS
# =========================================================

def load_partition(
    partition_name,
    batch_size=1024,
    shuffle=False,
    balanced=False,
    seed=42
):

    path = DATA_DIR / f"{partition_name}.npz"

    if not path.exists():

        raise FileNotFoundError(
            f"Partition introuvable : {path}"
        )

    # Interdire l'echantillonnage pondere
    # sur Validation et Test.

    if balanced and not partition_name.endswith("_train"):

        raise ValueError(
            "Echantillonnage pondere autorise "
            "uniquement sur Train."
        )

    with np.load(
        path,
        allow_pickle=False
    ) as data:

        X = data["X"]
        y = data["y"]

    mask = get_feature_mask()

    assert X.shape[1] == len(mask)

    X = np.ascontiguousarray(
        X[:, mask],
        dtype=np.float32
    )

    y = np.asarray(
        y,
        dtype=np.int64
    )

    assert np.isfinite(X).all()
    assert len(X) == len(y)
    assert np.isin(y, [0, 1, 2]).all()
    assert X.shape[1] == get_input_dim()

    dataset = TensorDataset(

        torch.from_numpy(X),

        torch.from_numpy(y)

    )

    sampler = None

    if balanced:

        sampler = create_weighted_sampler(
            y,
            alpha=SAMPLING_ALPHA,
            seed=seed
        )

        shuffle = False

    loader = DataLoader(

        dataset,

        batch_size=batch_size,

        shuffle=shuffle,

        sampler=sampler,

        num_workers=0,

        pin_memory=torch.cuda.is_available()

    )

    return loader
