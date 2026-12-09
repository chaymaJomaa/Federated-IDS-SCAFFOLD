
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "normalized_v2"

RESULTS_DIR = (
    ROOT / "results" / "final_v2"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

START = time.perf_counter()

CLASS_NAMES = [
    "Benign",
    "FTP-BruteForce",
    "SSH-Bruteforce"
]

print("=" * 65)
print("VERIFICATION FINALE - V2-B")
print("=" * 65)


# =====================================================
# 1. CHARGEMENT DU SCALER
# =====================================================

with np.load(
    DATA_DIR / "global_scaler.npz",
    allow_pickle=False
) as scaler:

    mask = ~scaler["constant_mask"].astype(bool)

    feature_names = (
        scaler["feature_names"][mask].tolist()
    )

assert len(feature_names) == 67

print("Caracteristiques actives :", len(feature_names))


# =====================================================
# 2. CHARGEMENT DES PARTITIONS
# =====================================================

partitions = {}

statistics = []

names = [

    f"agent_{i}_{split}"

    for i in range(1, 4)

    for split in ["train", "val"]

] + ["global_test"]

for name in names:

    with np.load(
        DATA_DIR / f"{name}.npz",
        allow_pickle=False
    ) as data:

        X = np.ascontiguousarray(
            data["X"][:, mask],
            dtype=np.float32
        )

        # Les labels Test restent reserves
        # a l'evaluation finale.

        y = (
            None if name == "global_test"
            else data["y"]
        )

    assert X.shape[1] == 67

    assert np.isfinite(X).all()

    X[X == 0] = 0

    if y is not None:

        assert len(X) == len(y)

        assert np.isin(y, [0, 1, 2]).all()

    hashes = pd.util.hash_pandas_object(
        pd.DataFrame(X),
        index=False
    ).to_numpy(dtype=np.uint64)

    partitions[name] = {
        "X": X,
        "hashes": hashes
    }

    record = {
        "partition": name,
        "samples": int(len(X)),
        "features": int(X.shape[1]),
        "invalid_values": 0
    }

    if y is not None:

        counts = np.bincount(
            y.astype(np.int64),
            minlength=3
        )

        for class_name, count in zip(
            CLASS_NAMES,
            counts
        ):

            record[class_name] = int(count)

    statistics.append(record)

    print("\n", name)

    print("Observations :", len(X))

    print("Dimensions :", X.shape[1])

    if y is not None:

        print("Classes :", counts.tolist())

    print("[OK] Partition valide")


# =====================================================
# 3. REGROUPEMENT PAR TYPE
# =====================================================

def combine(names):

    return {

        "X": np.concatenate([
            partitions[n]["X"]
            for n in names
        ]),

        "hashes": np.concatenate([
            partitions[n]["hashes"]
            for n in names
        ])
    }


train = combine([
    f"agent_{i}_train"
    for i in range(1, 4)
])

val = combine([
    f"agent_{i}_val"
    for i in range(1, 4)
])

test = partitions["global_test"]

assert len(train["X"]) == 433172

assert len(val["X"]) == 61883

assert len(test["X"]) == 123767


# =====================================================
# 4. VERIFICATION EXACTE
# =====================================================

def check_overlap(name, first, second):

    common = np.intersect1d(
        first["hashes"],
        second["hashes"]
    )

    idx1 = np.flatnonzero(
        np.isin(
            first["hashes"],
            common
        )
    )

    idx2 = np.flatnonzero(
        np.isin(
            second["hashes"],
            common
        )
    )

    keys1 = [
        first["X"][i].tobytes()
        for i in idx1
    ]

    keys2 = [
        second["X"][i].tobytes()
        for i in idx2
    ]

    exact = set(keys1) & set(keys2)

    affected_first = sum(
        key in exact
        for key in keys1
    )

    affected_second = sum(
        key in exact
        for key in keys2
    )

    result = {

        "comparison": name,

        "shared_hashes": int(len(common)),

        "exact_shared_profiles": int(len(exact)),

        "affected_rows_first": int(affected_first),

        "affected_rows_second": int(affected_second)
    }

    print("\n", name)

    print("Empreintes communes :", len(common))

    print("Profils exactement identiques :", len(exact))

    print("Observations concernees :", 
          affected_first, "/", affected_second)

    return result


print("\n" + "=" * 65)
print("INTEGRITE DES PARTITIONS")
print("=" * 65)

overlaps = [

    check_overlap("Train / Validation", train, val),

    check_overlap("Train / Test", train, test),

    check_overlap("Validation / Test", val, test)
]

clean = all(

    r["exact_shared_profiles"] == 0

    for r in overlaps
)


# =====================================================
# 5. VERIFICATION DU MODELE SAUVEGARDE
# =====================================================

model_path = (

    ROOT

    / "models"

    / "v2"

    / "weighted_sampling"

    / "run01"

    / "scaffold_global_latest.pth"
)

assert model_path.is_file(), (
    "Modele V2-B introuvable."
)

print("\n[OK] Fichier du modele V2-B present")

print("Modele :", model_path.name)


# =====================================================
# 6. SAUVEGARDE DU RAPPORT
# =====================================================

pd.DataFrame(statistics).to_csv(

    RESULTS_DIR / "partition_statistics.csv",

    index=False
)

pd.DataFrame(overlaps).to_csv(

    RESULTS_DIR / "partition_overlaps.csv",

    index=False
)

report = {

    "algorithm": "SCAFFOLD",

    "version": "V2-B",

    "imbalance_mode": "weighted_sampling",

    "num_agents": 3,

    "input_dim": 67,

    "train_samples": int(len(train["X"])),

    "validation_samples": int(len(val["X"])),

    "test_samples": int(len(test["X"])),

    "model_exists": model_path.is_file(),

    "partition_integrity_passed": clean,

    "overlaps": overlaps,

    "test_labels_used": False,

    "model_retrained": False,

    "dataset_modified": False,

    "execution_time_seconds":
        time.perf_counter() - START
}

with open(

    RESULTS_DIR / "integrity_report.json",

    "w",

    encoding="utf-8"

) as f:

    json.dump(
        report,
        f,
        indent=4
    )


# =====================================================
# 7. RESUME FINAL
# =====================================================

print("\n" + "=" * 65)
print("RESUME FINAL")
print("=" * 65)

print("Algorithme : SCAFFOLD")

print("Configuration : V2-B")

print("Agents : 3")

print("Caracteristiques : 67")

print("Train :", len(train["X"]))

print("Validation :", len(val["X"]))

print("Test :", len(test["X"]))

print("Modele sauvegarde : OK")

if clean:

    print("[OK] Aucun chevauchement exact")

else:

    print("[ATTENTION] Chevauchements confirmes")

    print("A documenter et exclure lors de")
    print("l'evaluation independante si necessaire.")

print("\n[OK] VERIFICATION TERMINEE")

print("[OK] DATASET NON MODIFIE")

print("[OK] AUCUN REENTRAINEMENT")

print("[OK] LABELS TEST NON UTILISES")
