
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "raw" / "cic.csv"
OUTPUT_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "cic_cleaned.csv"

CHUNK_SIZE = 100_000

LABEL_MAPPING = {
    "benign": 0,
    "ftp-bruteforce": 1,
    "ssh-bruteforce": 2
}

CLASS_NAMES = {
    0: "Benign",
    1: "FTP-BruteForce",
    2: "SSH-Bruteforce"
}

# Colonnes d'identification à exclure si présentes
EXCLUDED_COLUMNS = {
    "timestamp",
    "flow id",
    "src ip",
    "dst ip",
    "source ip",
    "destination ip",
    "simillarhttp",
    "unnamed: 0",
    "index"
}

start_time = time.perf_counter()

print("=" * 65)
print("NETTOYAGE DU DATASET CIC-IDS2018")
print("=" * 65)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Fichier introuvable : {INPUT_FILE}"
    )

# =========================================================
# 2. ANALYSE DES COLONNES
# =========================================================

header = pd.read_csv(INPUT_FILE, nrows=0)

original_columns = header.columns.tolist()

columns = [
    col.strip() for col in original_columns
]

if len(set(columns)) != len(columns):
    raise ValueError(
        "Noms de colonnes dupliqués après nettoyage."
    )

label_column = next(
    (
        col for col in columns
        if col.lower() == "label"
    ),
    None
)

if label_column is None:
    raise ValueError("Colonne Label introuvable.")

removed_columns = [
    col for col in columns
    if col.lower() in EXCLUDED_COLUMNS
    or col.lower().startswith("unnamed:")
]

feature_columns = [
    col for col in columns
    if col not in removed_columns
    and col != label_column
]

print("\n[1] ANALYSE DES COLONNES")
print("Colonnes originales :", len(columns))
print("Colonnes supprimées :", removed_columns)
print("Caractéristiques candidates :", len(feature_columns))

# =========================================================
# 3. INITIALISATION DES STATISTIQUES
# =========================================================

stats = {
    "original_rows": 0,
    "original_columns": len(columns),
    "removed_columns": removed_columns,
    "invalid_labels_removed": 0,
    "missing_cells": 0,
    "non_numeric_cells": 0,
    "infinite_cells": 0,
    "invalid_feature_rows_removed": 0,
    "duplicates_removed": 0,
    "conflicting_rows_removed": 0
}

distribution_before = {
    name: 0 for name in CLASS_NAMES.values()
}

cleaned_chunks = []

# =========================================================
# 4. LECTURE ET NETTOYAGE PAR BLOCS
# =========================================================

print("\n[2] NETTOYAGE DES OBSERVATIONS")

reader = pd.read_csv(
    INPUT_FILE,
    chunksize=CHUNK_SIZE,
    low_memory=False
)

for chunk_id, chunk in enumerate(reader, start=1):

    chunk.columns = chunk.columns.str.strip()

    original_size = len(chunk)
    stats["original_rows"] += original_size

    # -----------------------------------------------------
    # Normalisation et encodage des labels
    # -----------------------------------------------------

    labels = (
        chunk[label_column]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    encoded_labels = labels.map(LABEL_MAPPING)

    for class_id, class_name in CLASS_NAMES.items():
        distribution_before[class_name] += int(
            (encoded_labels == class_id).sum()
        )

    valid_label_mask = encoded_labels.notna()

    stats["invalid_labels_removed"] += int(
        (~valid_label_mask).sum()
    )

    # -----------------------------------------------------
    # Sélection des caractéristiques
    # -----------------------------------------------------

    features = chunk.loc[
        valid_label_mask, feature_columns
    ].copy()

    encoded_labels = encoded_labels.loc[
        valid_label_mask
    ]

    # -----------------------------------------------------
    # Détection des valeurs manquantes
    # -----------------------------------------------------

    missing_before = int(
        features.isna().sum().sum()
    )

    stats["missing_cells"] += missing_before

    # -----------------------------------------------------
    # Conversion des caractéristiques en numérique
    # -----------------------------------------------------

    features = features.apply(
        pd.to_numeric,
        errors="coerce"
    )

    missing_after = int(
        features.isna().sum().sum()
    )

    stats["non_numeric_cells"] += max(
        0, missing_after - missing_before
    )

    # Réduction de la consommation mémoire
    features = features.astype(np.float32)

    # -----------------------------------------------------
    # Détection des valeurs infinies
    # -----------------------------------------------------

    infinite_count = int(
        np.isinf(features.to_numpy()).sum()
    )

    stats["infinite_cells"] += infinite_count

    features.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    # -----------------------------------------------------
    # Suppression des observations invalides
    # -----------------------------------------------------

    valid_rows = features.notna().all(axis=1)

    stats["invalid_feature_rows_removed"] += int(
        (~valid_rows).sum()
    )

    features = features.loc[valid_rows].copy()

    # Ajout de la classe numérique
    features["Label"] = (
        encoded_labels
        .loc[valid_rows]
        .astype(np.int8)
    )

    cleaned_chunks.append(features)

    print(
        f"Bloc {chunk_id:02d} | "
        f"Original : {original_size:,} | "
        f"Conservé : {len(features):,}"
    )

# =========================================================
# 5. CONCATÉNATION DES BLOCS
# =========================================================

print("\n[3] CONCATÉNATION DES DONNÉES")

if not cleaned_chunks:
    raise ValueError("Aucune donnée disponible.")

df = pd.concat(
    cleaned_chunks,
    ignore_index=True
)

del cleaned_chunks

if df.empty:
    raise ValueError(
        "Toutes les observations ont été supprimées. "
        "Vérifiez les colonnes non numériques."
    )

print("Observations avant déduplication :", len(df))
# =========================================================
# 6. ANALYSE DES DOUBLONS SANS SUPPRESSION
# =========================================================

print("\n[4] ANALYSE DES DOUBLONS")

duplicate_mask = df.duplicated(keep="first")

stats["duplicates_detected"] = int(
    duplicate_mask.sum()
)

stats["duplicates_removed"] = 0

duplicate_distribution = (
    df.loc[duplicate_mask, "Label"]
    .value_counts()
    .to_dict()
)

stats["duplicates_by_class"] = {
    CLASS_NAMES[int(class_id)]: int(count)
    for class_id, count
    in duplicate_distribution.items()
}

print(
    "Doublons détectés :",
    stats["duplicates_detected"]
)

print("\nDoublons par classe :")

for name, count in stats["duplicates_by_class"].items():
    print(f"{name} : {count:,}")

print("Doublons conservés provisoirement.")

# =========================================================
# 7. ANALYSE DES LABELS CONTRADICTOIRES
# =========================================================

print("\n[5] ANALYSE DES CONFLITS DE CLASSES")

# Copie unique pour analyser les conflits
# sans modifier le dataset principal.

unique_df = df.drop_duplicates()

conflicting_mask = unique_df.duplicated(
    subset=feature_columns,
    keep=False
)

stats["conflicting_unique_rows_detected"] = int(
    conflicting_mask.sum()
)

stats["conflicting_rows_removed"] = 0

print(
    "Observations uniques contradictoires :",
    stats["conflicting_unique_rows_detected"]
)

del unique_df
del conflicting_mask

print("Observations conservées pour analyse.")
# =========================================================
# 8. VÉRIFICATION DES CLASSES
# =========================================================

print("\n[6] VÉRIFICATION FINALE")

present_classes = set(
    df["Label"].unique().tolist()
)

expected_classes = {0, 1, 2}

if present_classes != expected_classes:
    raise ValueError(
        f"Classes présentes : {present_classes}. "
        f"Classes attendues : {expected_classes}."
    )

assert not df.isna().any().any()
assert np.isfinite(df[feature_columns].to_numpy()).all()

# =========================================================
# 9. STATISTIQUES FINALES
# =========================================================

stats["final_rows"] = int(len(df))
stats["final_columns"] = int(df.shape[1])
stats["number_of_features"] = len(feature_columns)

stats["total_removed_rows"] = (
    stats["original_rows"] - stats["final_rows"]
)

stats["retention_percentage"] = round(
    stats["final_rows"]
    / stats["original_rows"] * 100,
    4
)

distribution_after = {}

print("\nDISTRIBUTION FINALE DES CLASSES")

for class_id, class_name in CLASS_NAMES.items():

    count = int(
        (df["Label"] == class_id).sum()
    )

    distribution_after[class_name] = count

    percentage = count / len(df) * 100

    print(
        f"{class_name:20s} : "
        f"{count:10,} ({percentage:.2f} %)"
    )

# =========================================================
# 10. SAUVEGARDE DU DATASET
# =========================================================

print("\n[7] SAUVEGARDE DU DATASET NETTOYÉ")

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("Dataset enregistré :", OUTPUT_FILE)

# =========================================================
# 11. SAUVEGARDE DES MÉTADONNÉES
# =========================================================

metadata = {
    "source_file": str(INPUT_FILE.relative_to(ROOT)),
    "cleaned_file": str(OUTPUT_FILE.relative_to(ROOT)),
    "feature_columns": feature_columns,
    "number_of_features": len(feature_columns),
    "label_mapping": {
        name: class_id
        for class_id, name in CLASS_NAMES.items()
    }
}

with open(
    OUTPUT_DIR / "metadata.json",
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
# 12. COMPARAISON AVANT / APRÈS
# =========================================================

comparison = pd.DataFrame({
    "Class": list(CLASS_NAMES.values()),
    "Before": [
        distribution_before[name]
        for name in CLASS_NAMES.values()
    ],
    "After": [
        distribution_after[name]
        for name in CLASS_NAMES.values()
    ]
})

comparison["Removed"] = (
    comparison["Before"] - comparison["After"]
)

comparison.to_csv(
    RESULTS_DIR / "cleaning_comparison.csv",
    index=False
)

# =========================================================
# 13. VISUALISATION
# =========================================================

print("\n[8] GÉNÉRATION DU GRAPHIQUE")

ax = comparison.set_index("Class")[
    ["Before", "After"]
].plot(
    kind="bar",
    figsize=(10, 6),
    color=["#527DAA", "#2E8B57"],
    width=0.65
)

ax.set_title(
    "Distribution des classes avant et après nettoyage"
)

ax.set_xlabel("Classes")
ax.set_ylabel("Nombre d'observations")
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "cleaning_distribution.png",
    dpi=200
)

plt.close()

# =========================================================
# 14. RAPPORT DE NETTOYAGE
# =========================================================

stats["distribution_before"] = distribution_before
stats["distribution_after"] = distribution_after

stats["execution_time_seconds"] = round(
    time.perf_counter() - start_time,
    2
)

with open(
    RESULTS_DIR / "cleaning_report.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        stats,
        f,
        indent=4,
        ensure_ascii=False
    )

# =========================================================
# 15. RÉSUMÉ
# =========================================================

print("\n" + "=" * 65)
print("RÉSUMÉ FINAL DU NETTOYAGE")
print("=" * 65)

print("Lignes originales :", stats["original_rows"])
print("Labels invalides :", stats["invalid_labels_removed"])
print("Cellules manquantes :", stats["missing_cells"])
print("Cellules non numériques :", stats["non_numeric_cells"])
print("Cellules infinies :", stats["infinite_cells"])
print("Lignes invalides :", stats["invalid_feature_rows_removed"])
print("Doublons supprimés :", stats["duplicates_removed"])
print("Lignes contradictoires :", stats["conflicting_rows_removed"])
print("Total lignes supprimées :", stats["total_removed_rows"])
print("Lignes finales :", stats["final_rows"])
print("Nombre de caractéristiques :", stats["number_of_features"])
print("Nombre de classes :", len(present_classes))
print("Données conservées :", stats["retention_percentage"], "%")
print("Temps d'exécution :", stats["execution_time_seconds"], "s")

print("\n[OK] NETTOYAGE TERMINÉ AVEC SUCCÈS")
print(
    "Doublons détectés :",
    stats["duplicates_detected"]
)

print(
    "Doublons par classe :",
    stats["duplicates_by_class"]
)

print(
    "Conflits détectés :",
    stats["conflicting_unique_rows_detected"]
)