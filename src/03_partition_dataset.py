
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd

# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data/processed/cic_cleaned.csv"
OUTPUT_DIR = ROOT / "data/clients"
RESULTS_DIR = ROOT / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
rng = np.random.default_rng(SEED)

CLASS_NAMES = {
    0: "Benign",
    1: "FTP-BruteForce",
    2: "SSH-Bruteforce"
}

PARTITIONS = [
    "agent_1_train",
    "agent_1_val",
    "agent_2_train",
    "agent_2_val",
    "agent_3_train",
    "agent_3_val",
    "global_test"
]

RATIOS = np.array([
    0.24,
    0.08 / 3,
    0.24,
    0.08 / 3,
    0.24,
    0.08 / 3,
    0.20
])

start = time.perf_counter()

print("=" * 65)
print("PARTITIONNEMENT PAR GROUPES - FEDERATED IDS")
print("=" * 65)

# =========================================================
# 2. CHARGEMENT DE LA BASE UNIQUE
# =========================================================

print("\n[1] Chargement du dataset...")

df = pd.read_csv(DATA_FILE, dtype="float32")

df["Label"] = df["Label"].astype("int8")

features = [
    col for col in df.columns
    if col != "Label"
]

X = df[features].to_numpy(
    dtype=np.float32,
    copy=True
)

y = df["Label"].to_numpy(dtype=np.int8)

assert len(features) == 78
assert set(np.unique(y)) == {0, 1, 2}
assert np.isfinite(X).all()

# Uniformiser les zéros positifs et négatifs
X[X == 0] = 0.0

print("Observations :", len(y))
print("Caracteristiques :", X.shape[1])

# =========================================================
# 3. IDENTIFICATION DES GROUPES
# =========================================================

print("\n[2] Identification des groupes...")

hashes = pd.util.hash_pandas_object(
    pd.DataFrame(X, columns=features),
    index=False
).to_numpy()

unique_hashes, group_ids = np.unique(
    hashes,
    return_inverse=True
)

group_ids = group_ids.reshape(-1)

n_groups = len(unique_hashes)

print("Nombre de groupes :", n_groups)

del df
del hashes

# =========================================================
# 4. DISTRIBUTION DES CLASSES PAR GROUPE
# =========================================================

print("\n[3] Analyse des groupes...")

group_counts = np.zeros(
    (n_groups, 3),
    dtype=np.int64
)

np.add.at(
    group_counts,
    (group_ids, y),
    1
)

class_totals = np.bincount(
    y,
    minlength=3
)

mixed_groups = int(
    ((group_counts > 0).sum(axis=1) > 1).sum()
)

print("Groupes mixtes :", mixed_groups)

for class_id, name in CLASS_NAMES.items():

    print(
        name,
        ":",
        int(class_totals[class_id])
    )

# =========================================================
# 5. OBJECTIFS DE REPARTITION
# =========================================================

print("\n[4] Calcul des proportions cibles...")

targets = (
    RATIOS[:, None]
    * class_totals[None, :]
)

assigned_counts = np.zeros(
    (len(PARTITIONS), 3),
    dtype=np.int64
)

group_assignment = np.full(
    n_groups,
    -1,
    dtype=np.int8
)

# Importance relative de chaque groupe
# pour chacune des trois classes.

normalized_counts = (
    group_counts / class_totals
)

priorities = normalized_counts.max(axis=1)

# Melange reproductible pour les groupes
# de meme importance.

random_order = rng.permutation(n_groups)

order = random_order[
    np.argsort(
        -priorities[random_order],
        kind="stable"
    )
]

# =========================================================
# 6. ATTRIBUTION AMELIOREE DES GROUPES
# =========================================================

print("\n[5] Repartition amelioree des groupes...")

# ---------------------------------------------------------
# 6.1. Nombre de profils distincts par classe
# ---------------------------------------------------------

groups_per_class = (
    group_counts > 0
).sum(axis=0)

print("\nNombre de groupes par classe :")

for class_id, name in CLASS_NAMES.items():

    print(
        f"{name} : "
        f"{groups_per_class[class_id]:,}"
    )

# Priorite aux classes ayant le moins
# de profils distincts.

class_order = np.argsort(groups_per_class)

MIN_GROUPS_PER_CLASS = 3

# ---------------------------------------------------------
# 6.2. Attribution prioritaire des groupes
# ---------------------------------------------------------

print("\nAttribution prioritaire des classes...")

for class_id in class_order:

    class_id = int(class_id)

    candidates = np.flatnonzero(
        group_counts[:, class_id] > 0
    )

    # Priorite aux groupes contenant
    # une seule classe.

    pure_candidates = candidates[
        (group_counts[candidates] > 0)
        .sum(axis=1) == 1
    ]

    required_groups = (
        len(PARTITIONS) * MIN_GROUPS_PER_CLASS
    )

    if len(pure_candidates) < required_groups:

        raise ValueError(
            f"Profils purs insuffisants pour "
            f"{CLASS_NAMES[class_id]}"
        )

    # Commencer par les petites partitions :
    # ensembles de validation, puis test,
    # puis ensembles d'entrainement.

    partition_order = np.argsort(RATIOS)

    for partition_id in partition_order:

        partition_id = int(partition_id)

        for _ in range(MIN_GROUPS_PER_CLASS):

            available = pure_candidates[
                group_assignment[pure_candidates] == -1
            ]

            if len(available) == 0:

                raise ValueError(
                    "Aucun groupe disponible."
                )

            # Choisir un groupe proche d'une
            # fraction de l'effectif cible.

            desired_size = max(
                1.0,
                targets[partition_id, class_id]
                / (MIN_GROUPS_PER_CLASS * 4)
            )

            distances = np.abs(
                group_counts[available, class_id]
                - desired_size
            )

            chosen_group = available[
                np.argmin(distances)
            ]

            group_assignment[chosen_group] = (
                partition_id
            )

            assigned_counts[partition_id] += (
                group_counts[chosen_group]
            )

    print(
        f"[OK] {CLASS_NAMES[class_id]} : "
        f"profils reserves dans les 7 partitions."
    )

# ---------------------------------------------------------
# 6.3. Attribution des groupes restants
# ---------------------------------------------------------

print("\nAttribution des groupes restants...")

for position, group_id in enumerate(order):

    # Ignorer les groupes deja attribues.

    if group_assignment[group_id] != -1:
        continue

    counts = group_counts[group_id]

    weight = normalized_counts[group_id]

    deficits = (
        targets - assigned_counts
    ) / class_totals

    scores = deficits @ weight

    chosen = int(np.argmax(scores))

    group_assignment[group_id] = chosen

    assigned_counts[chosen] += counts

    if (position + 1) % 100000 == 0:

        print(
            f"Groupes traites : "
            f"{position + 1:,}/{n_groups:,}"
        )

# ---------------------------------------------------------
# 6.4. Verification de l'attribution
# ---------------------------------------------------------

assert np.all(group_assignment >= 0)

row_assignment = group_assignment[group_ids]

print("\nDistribution apres correction :")

distribution_df = pd.DataFrame(
    assigned_counts,
    index=PARTITIONS,
    columns=[
        "Benign",
        "FTP-BruteForce",
        "SSH-Bruteforce"
    ]
)

print(distribution_df.to_string())

print("\nVerification des profils par classe :")

for partition_id, name in enumerate(PARTITIONS):

    mask = group_assignment == partition_id

    unique_counts = (
        group_counts[mask] > 0
    ).sum(axis=0)

    print(
        f"{name} : "
        f"Benign={unique_counts[0]}, "
        f"FTP={unique_counts[1]}, "
        f"SSH={unique_counts[2]}"
    )

    assert np.all(
        unique_counts >= MIN_GROUPS_PER_CLASS
    ), f"Diversite insuffisante dans {name}"

print("[OK] Attribution amelioree terminee.")

# =========================================================
# 7. VERIFICATION AVANT SAUVEGARDE
# =========================================================

print("\n[6] Verification des partitions...")

assert assigned_counts.sum() == len(y)

assert np.array_equal(
    assigned_counts.sum(axis=0),
    class_totals
)

# Chaque partition doit contenir les trois classes.

if np.any(assigned_counts == 0):

    print("\nDistribution obtenue :")
    print(assigned_counts)

    raise ValueError(
        "Une partition ne contient pas toutes "
        "les classes. Repartition a ajuster."
    )

# Verification de l'absence de groupes partages.

group_sets = []

for partition_id in range(len(PARTITIONS)):

    groups = set(
        group_ids[
            row_assignment == partition_id
        ].tolist()
    )

    group_sets.append(groups)

for i in range(len(group_sets)):

    for j in range(i + 1, len(group_sets)):

        assert group_sets[i].isdisjoint(
            group_sets[j]
        ), "Fuite entre partitions !"

print("[OK] Aucun groupe partage.")

# =========================================================
# 8. SAUVEGARDE DES PARTITIONS
# =========================================================

print("\n[7] Sauvegarde des partitions...")

report = []

for partition_id, name in enumerate(PARTITIONS):

    indices = np.flatnonzero(
        row_assignment == partition_id
    )

    rng.shuffle(indices)

    X_part = X[indices]
    y_part = y[indices]

    output_file = OUTPUT_DIR / f"{name}.npz"

    np.savez(
        output_file,
        X=X_part,
        y=y_part,
        group_ids=group_ids[indices]
    )

    counts = np.bincount(
        y_part,
        minlength=3
    )

    unique_per_class = {}

    for class_id, class_name in CLASS_NAMES.items():

        unique_per_class[class_name] = int(
            np.unique(
                group_ids[
                    indices[y_part == class_id]
                ]
            ).size
        )

    entry = {
        "partition": name,
        "rows": int(len(indices)),
        "target_percentage": float(
            RATIOS[partition_id] * 100
        ),
        "actual_percentage": round(
            len(indices) / len(y) * 100,
            4
        ),
        "unique_groups": len(
            group_sets[partition_id]
        ),
        "Benign": int(counts[0]),
        "FTP-BruteForce": int(counts[1]),
        "SSH-Bruteforce": int(counts[2]),
        "unique_groups_per_class": unique_per_class
    }

    report.append(entry)

    print(f"\n{name}")
    print("Observations :", len(indices))
    print("Benign :", counts[0])
    print("FTP-BruteForce :", counts[1])
    print("SSH-Bruteforce :", counts[2])
    print("Groupes uniques :", entry["unique_groups"])
    print("Profils par classe :", unique_per_class)

    del X_part
    del y_part

# =========================================================
# 9. RAPPORT DE PARTITIONNEMENT
# =========================================================

summary = pd.DataFrame(report)

summary.to_csv(
    RESULTS_DIR / "partition_distribution.csv",
    index=False
)

metadata = {
    "seed": SEED,
    "method": "Grouped class-balanced greedy split",
    "total_rows": int(len(y)),
    "total_groups": int(n_groups),
    "number_of_features": len(features),
    "feature_names": features,
    "number_of_agents": 3,
    "mixed_label_groups": mixed_groups,
    "group_overlap": 0,
    "normalization_applied": False,
    "partitions": report,
    "execution_time_seconds": round(
        time.perf_counter() - start,
        2
    )
}

with open(
    RESULTS_DIR / "partition_report.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metadata,
        f,
        indent=4,
        ensure_ascii=False
    )

# =========================================================
# 10. RESUME FINAL
# =========================================================

print("\n" + "=" * 65)
print("RESUME DU PARTITIONNEMENT")
print("=" * 65)

print(
    summary[
        [
            "partition",
            "rows",
            "Benign",
            "FTP-BruteForce",
            "SSH-Bruteforce"
        ]
    ].to_string(index=False)
)

print("\nTotal observations :", len(y))
print("Nombre de partitions :", len(PARTITIONS))
print("Groupes partages : 0")
print("Nombre de caracteristiques :", len(features))
print("Standardisation : non appliquee")

print(
    "Temps d'execution :",
    metadata["execution_time_seconds"],
    "s"
)

print("\n[OK] PARTITIONNEMENT TERMINE")
