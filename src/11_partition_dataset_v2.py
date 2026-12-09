
from pathlib import Path
import json

import numpy as np
import pandas as pd

# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed_v2"
OUTPUT_DIR = ROOT / "data" / "clients_v2"
RESULTS_DIR = ROOT / "results" / "partition_v2"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
NUM_AGENTS = 3

rng = np.random.default_rng(SEED)

LABEL_NAMES = {
    0: "Benign",
    1: "FTP-BruteForce",
    2: "SSH-Bruteforce"
}

# =========================================================
# 1. CHARGEMENT DU DATASET V2
# =========================================================

print("=" * 65)
print("PARTITIONNEMENT NON-IID - DATASET V2")
print("=" * 65)

with open(
    DATA_DIR / "metadata.json",
    encoding="utf-8"
) as f:
    metadata = json.load(f)

feature_columns = metadata["feature_columns"]

df = pd.read_csv(
    DATA_DIR / "cic_cleaned_v2.csv",
    dtype={
        **{
            feature: np.float32
            for feature in feature_columns
        },
        "Label": np.int64
    },
    low_memory=False
)

print("\nObservations :", len(df))
print("Caracteristiques :", len(feature_columns))

X = df[feature_columns].to_numpy(
    dtype=np.float32
)

y = df["Label"].to_numpy(
    dtype=np.int64
)

assert np.isfinite(X).all()
assert set(np.unique(y)) == {0, 1, 2}

# Verifier les profils apres relecture du CSV

if df.duplicated(subset=feature_columns).any():
    raise RuntimeError(
        "Profils identiques detectes apres relecture."
    )

group_ids = pd.util.hash_pandas_object(
    df[feature_columns],
    index=False
).to_numpy(dtype=np.uint64)

assert len(np.unique(group_ids)) == len(df)

# =========================================================
# 2. INITIALISATION DES PARTITIONS
# =========================================================

partitions = {
    "agent_1_train": [],
    "agent_1_val": [],
    "agent_2_train": [],
    "agent_2_val": [],
    "agent_3_train": [],
    "agent_3_val": [],
    "global_test": []
}

# Distributions volontairement heterogenes

train_proportions = {
    0: [0.50, 0.30, 0.20],
    1: [1/3, 1/3, 1/3],
    2: [0.20, 0.30, 0.50]
}


def allocate_counts(total, proportions):

    proportions = np.asarray(
        proportions,
        dtype=np.float64
    )

    proportions /= proportions.sum()

    exact = total * proportions

    counts = np.floor(exact).astype(int)

    remaining = total - counts.sum()

    order = np.argsort(
        -(exact - counts)
    )

    counts[order[:remaining]] += 1

    assert counts.sum() == total

    return counts


# =========================================================
# 3. PARTITIONNEMENT PAR CLASSE
# =========================================================

for class_id in (0, 1, 2):

    indices = np.where(
        y == class_id
    )[0]

    rng.shuffle(indices)

    total = len(indices)

    if class_id == 1:

        # Cas particulier FTP-BruteForce

        if total != 46:
            raise ValueError(
                "Effectif FTP different de 46."
            )

        n_train = 30
        n_val = 6
        n_test = 10

    else:

        n_train = int(total * 0.70)
        n_val = int(total * 0.10)

        n_test = total - n_train - n_val

    train_indices = indices[:n_train]

    val_indices = indices[
        n_train:n_train + n_val
    ]

    test_indices = indices[
        n_train + n_val:
    ]

    partitions["global_test"].extend(
        test_indices.tolist()
    )

    # Repartition Non-IID du Train

    train_counts = allocate_counts(
        n_train,
        train_proportions[class_id]
    )

    # Repartition equilibree de la validation

    val_counts = allocate_counts(
        n_val,
        [1/3, 1/3, 1/3]
    )

    train_offset = 0
    val_offset = 0

    for agent in range(NUM_AGENTS):

        nt = train_counts[agent]
        nv = val_counts[agent]

        agent_train = train_indices[
            train_offset:train_offset + nt
        ]

        agent_val = val_indices[
            val_offset:val_offset + nv
        ]

        partitions[
            f"agent_{agent + 1}_train"
        ].extend(agent_train.tolist())

        partitions[
            f"agent_{agent + 1}_val"
        ].extend(agent_val.tolist())

        train_offset += nt
        val_offset += nv

    print(
        f"\nClasse : {LABEL_NAMES[class_id]}"
    )

    print("Total :", total)
    print("Train :", n_train)
    print("Validation :", n_val)
    print("Test :", n_test)

# =========================================================
# 4. VERIFICATION DE LA SEPARATION
# =========================================================

all_indices = np.concatenate([
    np.asarray(indices, dtype=np.int64)
    for indices in partitions.values()
])

assert len(all_indices) == len(df)

assert len(
    np.unique(all_indices)
) == len(df)

all_groups = np.concatenate([
    group_ids[indices]
    for indices in partitions.values()
])

assert len(
    np.unique(all_groups)
) == len(df)

print("\n[OK] Aucune observation partagee")
print("[OK] Aucun profil partage")
print("[OK] Toutes les observations conservees")

# =========================================================
# 5. SAUVEGARDE DES PARTITIONS
# =========================================================

records = []

for name, indices in partitions.items():

    indices = np.asarray(
        indices,
        dtype=np.int64
    )

    rng.shuffle(indices)

    X_local = X[indices]
    y_local = y[indices]

    groups_local = group_ids[indices]

    counts = np.bincount(
        y_local,
        minlength=3
    )

    assert all(counts > 0)

    np.savez_compressed(
        OUTPUT_DIR / f"{name}.npz",
        X=X_local,
        y=y_local,
        group_ids=groups_local
    )

    records.append({
        "partition": name,
        "observations": len(indices),
        "Benign": int(counts[0]),
        "FTP-BruteForce": int(counts[1]),
        "SSH-Bruteforce": int(counts[2])
    })

# =========================================================
# 6. RAPPORT FINAL
# =========================================================

report_df = pd.DataFrame(records)

report_df.to_csv(
    RESULTS_DIR / "partition_distribution_v2.csv",
    index=False
)

report = {
    "version": "V2",
    "seed": SEED,
    "num_agents": NUM_AGENTS,
    "num_features": len(feature_columns),
    "feature_columns": feature_columns,
    "total_samples": len(df),
    "shared_profiles": 0,
    "train_proportions": train_proportions,
    "partitions": records
}

with open(
    RESULTS_DIR / "partition_report_v2.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        indent=4
    )

print("\n" + "=" * 65)
print("DISTRIBUTION FINALE V2")
print("=" * 65)

print(report_df.to_string(index=False))

print("\nTotal :", report_df["observations"].sum())

print("[OK] PARTITIONNEMENT NON-IID V2 TERMINE")
print("[OK] PARTITIONS V1 CONSERVEES")
