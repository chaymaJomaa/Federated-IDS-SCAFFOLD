
from pathlib import Path
import numpy as np
import pandas as pd
import json
import time

# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "clients"
OUTPUT_DIR = ROOT / "data" / "normalized"
RESULTS_DIR = ROOT / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PARTITIONS = [
    "agent_1_train",
    "agent_2_train",
    "agent_3_train"
]

ALL_PARTITIONS = [
    "agent_1_train",
    "agent_1_val",
    "agent_2_train",
    "agent_2_val",
    "agent_3_train",
    "agent_3_val",
    "global_test"
]

start = time.perf_counter()

print("=" * 65)
print("STANDARDISATION FEDEREE - FEDERATED IDS")
print("=" * 65)

# Chargement des noms des caracteristiques

with open(
    ROOT / "data/processed/metadata.json",
    encoding="utf-8"
) as f:
    metadata = json.load(f)

feature_names = metadata["feature_columns"]

N_FEATURES = len(feature_names)

# =========================================================
# 2. CALCUL DES STATISTIQUES LOCALES
# =========================================================

print("\n[1] Calcul des statistiques locales")

local_statistics = []

for agent_id, name in enumerate(
    TRAIN_PARTITIONS,
    start=1
):

    with np.load(
        INPUT_DIR / f"{name}.npz",
        allow_pickle=False
    ) as data:

        X = data["X"].astype(np.float64)

    assert X.shape[1] == N_FEATURES
    assert np.isfinite(X).all()

    n = len(X)

    local_mean = X.mean(axis=0)

    local_variance = X.var(
        axis=0,
        ddof=0
    )

    local_statistics.append({
        "agent": agent_id,
        "n": n,
        "mean": local_mean,
        "variance": local_variance
    })

    print(f"\nAgent IDS {agent_id}")
    print("Observations locales :", n)
    print("Caracteristiques :", X.shape[1])
    print("Statistiques locales calculees.")

    del X

# =========================================================
# 3. AGREGATION FEDEREE
# =========================================================

print("\n[2] Agregation des statistiques")

total_samples = sum(
    s["n"] for s in local_statistics
)

global_mean = sum(
    s["n"] * s["mean"]
    for s in local_statistics
) / total_samples

global_variance = sum(
    s["n"] * (
        s["variance"]
        + (s["mean"] - global_mean) ** 2
    )
    for s in local_statistics
) / total_samples

global_variance = np.maximum(
    global_variance,
    0.0
)

global_std = np.sqrt(global_variance)

# Eviter la division par zero pour
# les caracteristiques constantes.

constant_mask = global_std == 0

safe_std = global_std.copy()
safe_std[constant_mask] = 1.0

assert np.isfinite(global_mean).all()
assert np.isfinite(safe_std).all()

print(
    "Observations utilisees :",
    total_samples
)

print(
    "Caracteristiques constantes :",
    int(constant_mask.sum())
)

# =========================================================
# 4. SAUVEGARDE DU STANDARDISEUR GLOBAL
# =========================================================

print("\n[3] Sauvegarde du standardiseur")

np.savez(
    OUTPUT_DIR / "global_scaler.npz",
    mean=global_mean,
    std=safe_std,
    variance=global_variance,
    constant_mask=constant_mask,
    feature_names=np.array(feature_names),
    n_samples=total_samples
)

scaler_table = pd.DataFrame({
    "Feature": feature_names,
    "Global_Mean": global_mean,
    "Global_Std": global_std,
    "Constant": constant_mask
})

scaler_table.to_csv(
    RESULTS_DIR / "global_scaler_statistics.csv",
    index=False
)

print("[OK] Standardiseur global sauvegarde.")

# =========================================================
# 5. STANDARDISATION DES SEPT PARTITIONS
# =========================================================

print("\n[4] Standardisation des partitions")

partition_results = []

train_sum = np.zeros(
    N_FEATURES,
    dtype=np.float64
)

train_sum_squares = np.zeros(
    N_FEATURES,
    dtype=np.float64
)

normalized_train_count = 0

for name in ALL_PARTITIONS:

    with np.load(
        INPUT_DIR / f"{name}.npz",
        allow_pickle=False
    ) as data:

        X = data["X"].astype(np.float64)
        y = data["y"]
        group_ids = data["group_ids"]

    # Z-score avec les statistiques globales

    X_normalized = (
        (X - global_mean) / safe_std
    ).astype(np.float32)

    # Verification des dimensions

    assert X_normalized.shape == X.shape
    assert len(X_normalized) == len(y)
    assert len(y) == len(group_ids)

    # Verification des valeurs numeriques

    if not np.isfinite(X_normalized).all():
        raise ValueError(
            f"Valeurs invalides dans {name}"
        )

    # Sauvegarde sans modifier les labels

    np.savez(
        OUTPUT_DIR / f"{name}.npz",
        X=X_normalized,
        y=y,
        group_ids=group_ids
    )

    # Verification globale uniquement
    # sur les ensembles d'entrainement

    if name in TRAIN_PARTITIONS:

        Z = X_normalized.astype(np.float64)

        train_sum += Z.sum(axis=0)

        train_sum_squares += (
            Z ** 2
        ).sum(axis=0)

        normalized_train_count += len(Z)

        del Z

    partition_results.append({
        "partition": name,
        "rows": len(y),
        "features": X_normalized.shape[1],
        "dtype": str(X_normalized.dtype),
        "finite_values": True
    })

    print(f"\n{name}")
    print("Observations :", len(y))
    print("Dimensions :", X_normalized.shape)
    print("Type :", X_normalized.dtype)
    print("[OK] Standardisation terminee")

    del X
    del X_normalized

# =========================================================
# 6. VERIFICATION DE LA STANDARDISATION
# =========================================================

print("\n[5] Verification globale")

assert normalized_train_count == total_samples

normalized_global_mean = (
    train_sum / normalized_train_count
)

normalized_global_var = (
    train_sum_squares / normalized_train_count
    - normalized_global_mean ** 2
)

normalized_global_std = np.sqrt(
    np.maximum(normalized_global_var, 0)
)

non_constant = ~constant_mask

mean_error = float(
    np.max(np.abs(normalized_global_mean))
)

std_error = float(
    np.max(
        np.abs(
            normalized_global_std[non_constant] - 1
        )
    )
)

print(
    "Ecart maximal a la moyenne zero :",
    mean_error
)

print(
    "Ecart maximal a l'ecart-type un :",
    std_error
)

# Tolerance liee a la precision float32

assert mean_error < 1e-4

assert std_error < 1e-4

print("[OK] Standardisation globale validee.")

# =========================================================
# 7. RAPPORT FINAL
# =========================================================

report = {
    "method": "Federated Z-score standardization",
    "number_of_agents": 3,
    "training_samples_used": total_samples,
    "number_of_features": N_FEATURES,
    "constant_features": [
        feature_names[i]
        for i in np.flatnonzero(constant_mask)
    ],
    "validation_used_for_fit": False,
    "test_used_for_fit": False,
    "maximum_mean_error": mean_error,
    "maximum_std_error": std_error,
    "partitions": partition_results,
    "execution_time_seconds": round(
        time.perf_counter() - start,
        2
    )
}

with open(
    RESULTS_DIR / "normalization_report.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        indent=4,
        ensure_ascii=False
    )

print("\n" + "=" * 65)
print("RESUME FINAL DE LA STANDARDISATION")
print("=" * 65)

print("Nombre d'agents : 3")
print("Observations pour le calcul :", total_samples)
print("Caracteristiques :", N_FEATURES)
print("Partitions standardisees :", len(ALL_PARTITIONS))
print("Caracteristiques constantes :", constant_mask.sum())
print("Test utilise pour le calcul : NON")
print("Validation utilisee pour le calcul : NON")
print("Valeurs invalides : 0")
print("Type numerique : float32")
print("Temps :", report["execution_time_seconds"], "s")

print("\n[OK] STANDARDISATION FEDEREE TERMINEE")
