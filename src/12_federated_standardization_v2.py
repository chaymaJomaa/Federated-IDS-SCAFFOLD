
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "clients_v2"

OUTPUT_DIR = ROOT / "data" / "normalized_v2"

RESULTS_DIR = ROOT / "results" / "normalization_v2"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NUM_AGENTS = 3
EPSILON = 1e-12

start = time.perf_counter()

print("=" * 65)
print("STANDARDISATION FEDEREE - DATASET V2")
print("=" * 65)


# =========================================================
# 2. CHARGEMENT DES METADONNEES
# =========================================================

with open(
    ROOT / "data" / "processed_v2" / "metadata.json",
    encoding="utf-8"
) as f:

    metadata = json.load(f)

feature_names = metadata["feature_columns"]

num_features = len(feature_names)

print("\nCaracteristiques originales :", num_features)


# =========================================================
# 3. CALCUL DES STATISTIQUES LOCALES
# =========================================================

local_statistics = []

print("\n[1] Statistiques locales Train")

for agent_id in range(1, NUM_AGENTS + 1):

    path = (
        INPUT_DIR
        / f"agent_{agent_id}_train.npz"
    )

    with np.load(path, allow_pickle=False) as data:

        X = data["X"].astype(np.float64)

    assert X.shape[1] == num_features
    assert np.isfinite(X).all()

    n = len(X)

    local_mean = X.mean(axis=0)

    local_variance = X.var(axis=0)

    local_statistics.append({

        "agent_id": agent_id,

        "n_samples": n,

        "mean": local_mean,

        "variance": local_variance

    })

    print(
        f"Agent {agent_id} : "
        f"{n} observations"
    )

    del X


# =========================================================
# 4. AGREGATION FEDEREE DES MOYENNES
# =========================================================

print("\n[2] Agregation des statistiques")

total_samples = sum(
    stat["n_samples"]
    for stat in local_statistics
)

global_mean = sum(

    stat["n_samples"] * stat["mean"]

    for stat in local_statistics

) / total_samples


# =========================================================
# 5. AGREGATION FEDEREE DES VARIANCES
# =========================================================

global_variance = sum(

    stat["n_samples"] * (

        stat["variance"]

        + (stat["mean"] - global_mean) ** 2

    )

    for stat in local_statistics

) / total_samples

global_variance = np.maximum(
    global_variance,
    0.0
)

global_std = np.sqrt(
    global_variance
)

assert np.isfinite(global_mean).all()
assert np.isfinite(global_std).all()

print("Observations Train :", total_samples)

assert total_samples == 433172


# =========================================================
# 6. DETECTION DES CARACTERISTIQUES CONSTANTES
# =========================================================

print("\n[3] Caracteristiques constantes")

constant_mask = global_std <= EPSILON

constant_features = [

    name

    for name, constant in zip(
        feature_names,
        constant_mask
    )

    if constant

]

num_constant = int(
    constant_mask.sum()
)

num_active = num_features - num_constant

print("Nombre de constantes :", num_constant)

for name in constant_features:

    print("-", name)

# Eviter la division par zero

safe_std = global_std.copy()

safe_std[constant_mask] = 1.0

print("Caracteristiques actives :", num_active)


# =========================================================
# 7. SAUVEGARDE DU SCALER V2
# =========================================================

np.savez_compressed(

    OUTPUT_DIR / "global_scaler.npz",

    mean=global_mean,

    std=safe_std,

    variance=global_variance,

    constant_mask=constant_mask,

    feature_names=np.asarray(
        feature_names,
        dtype=str
    ),

    n_samples=total_samples

)

print("\n[OK] Scaler global V2 sauvegarde")


# =========================================================
# 8. STANDARDISATION DES SEPT PARTITIONS
# =========================================================

partitions = [

    "agent_1_train",

    "agent_1_val",

    "agent_2_train",

    "agent_2_val",

    "agent_3_train",

    "agent_3_val",

    "global_test"

]

records = []

print("\n[4] Standardisation des partitions")

for name in partitions:

    with np.load(

        INPUT_DIR / f"{name}.npz",

        allow_pickle=False

    ) as data:

        X = data["X"].astype(np.float64)

        y = data["y"].copy()

        group_ids = data["group_ids"].copy()

    # Standardisation avec les statistiques
    # calculees exclusivement sur Train.

    X_normalized = (

        (X - global_mean) / safe_std

    ).astype(np.float32)

    assert np.isfinite(X_normalized).all()

    assert len(X_normalized) == len(y)

    assert len(y) == len(group_ids)

    np.savez_compressed(

        OUTPUT_DIR / f"{name}.npz",

        X=X_normalized,

        y=y,

        group_ids=group_ids

    )

    records.append({

        "partition": name,

        "observations": len(y),

        "features": X_normalized.shape[1],

        "invalid_values": 0

    })

    print(
        f"{name} : "
        f"{len(y)} observations - OK"
    )

    del X
    del X_normalized


# =========================================================
# 9. VERIFICATION DE LA STANDARDISATION
# =========================================================

print("\n[5] Verification globale Train")

sum_features = np.zeros(
    num_features,
    dtype=np.float64
)

sum_squared_features = np.zeros(
    num_features,
    dtype=np.float64
)

verified_samples = 0

for agent_id in range(1, NUM_AGENTS + 1):

    with np.load(

        OUTPUT_DIR / f"agent_{agent_id}_train.npz",

        allow_pickle=False

    ) as data:

        X = data["X"].astype(np.float64)

    sum_features += X.sum(axis=0)

    sum_squared_features += (
        X ** 2
    ).sum(axis=0)

    verified_samples += len(X)

    del X

verified_mean = (
    sum_features / verified_samples
)

verified_variance = (

    sum_squared_features / verified_samples

    - verified_mean ** 2

)

verified_std = np.sqrt(

    np.maximum(
        verified_variance,
        0.0
    )

)

active_mask = ~constant_mask

mean_error = float(

    np.max(
        np.abs(
            verified_mean[active_mask]
        )
    )

)

std_error = float(

    np.max(
        np.abs(
            verified_std[active_mask] - 1
        )
    )

)

assert verified_samples == total_samples

assert mean_error < 1e-5

assert std_error < 1e-5

print("Erreur maximale moyenne :", mean_error)

print("Erreur maximale ecart-type :", std_error)

print("[OK] Moyennes proches de zero")

print("[OK] Ecarts-types proches de un")


# =========================================================
# 10. SAUVEGARDE DES STATISTIQUES
# =========================================================

statistics_df = pd.DataFrame({

    "feature": feature_names,

    "global_mean": global_mean,

    "global_variance": global_variance,

    "global_std": global_std,

    "is_constant": constant_mask,

    "normalized_train_mean": verified_mean,

    "normalized_train_std": verified_std

})

statistics_df.to_csv(

    RESULTS_DIR / "global_scaler_statistics_v2.csv",

    index=False

)

elapsed = time.perf_counter() - start

report = {

    "version": "V2",

    "method": "Federated standardization",

    "num_agents": NUM_AGENTS,

    "train_samples": total_samples,

    "original_features": num_features,

    "constant_features_count": num_constant,

    "constant_features": constant_features,

    "active_features": num_active,

    "mean_error": mean_error,

    "std_error": std_error,

    "partitions": records,

    "execution_time_seconds": elapsed

}

with open(

    RESULTS_DIR / "normalization_report_v2.json",

    "w",

    encoding="utf-8"

) as f:

    json.dump(
        report,
        f,
        indent=4
    )


# =========================================================
# 11. RESUME FINAL
# =========================================================

print("\n" + "=" * 65)
print("RESUME STANDARDISATION V2")
print("=" * 65)

print("Agents :", NUM_AGENTS)

print("Observations Train :", total_samples)

print("Caracteristiques originales :", num_features)

print("Caracteristiques constantes :", num_constant)

print("Caracteristiques actives :", num_active)

print("Partitions normalisees :", len(partitions))

print("Erreur moyenne :", mean_error)

print("Erreur ecart-type :", std_error)

print(
    "Temps d'execution :",
    round(elapsed, 2),
    "secondes"
)

print("\n[OK] STANDARDISATION FEDEREE V2 TERMINEE")

print("[OK] SCALER CALCULE UNIQUEMENT SUR TRAIN")

print("[OK] DONNEES V1 CONSERVEES")
