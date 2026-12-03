
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "data" / "raw" / "cic.csv"

OUTPUT_DIR = ROOT / "data" / "processed_v2"

RESULTS_DIR = ROOT / "results" / "cleaning_v2"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

LABEL_MAPPING = {
    "Benign": 0,
    "FTP-BruteForce": 1,
    "SSH-Bruteforce": 2
}

start = time.perf_counter()

print("=" * 65)
print("NETTOYAGE SCIENTIFIQUE CIC-IDS2018 - V2")
print("=" * 65)


# =========================================================
# 2. CHARGEMENT DU DATASET ORIGINAL
# =========================================================

df = pd.read_csv(
    INPUT_PATH,
    low_memory=False
)

df.columns = df.columns.str.strip()

original_rows = len(df)

print("\n[1] Dataset original")
print("Observations :", original_rows)
print("Colonnes :", len(df.columns))

df["Label"] = (
    df["Label"]
    .astype(str)
    .str.strip()
)

initial_distribution = (
    df["Label"]
    .value_counts()
    .to_dict()
)


# =========================================================
# 3. SUPPRESSION DES DATES ANORMALES
# =========================================================

print("\n[2] Verification temporelle")

dates = (
    df["Timestamp"]
    .astype(str)
    .str.split()
    .str[0]
)

valid_dates = dates.eq("14/02/2018")

invalid_date_rows = int(
    (~valid_dates).sum()
)

df = df.loc[valid_dates].copy()

print(
    "Dates anormales supprimees :",
    invalid_date_rows
)

print("Observations restantes :", len(df))


# =========================================================
# 4. VERIFICATION DES LABELS
# =========================================================

valid_labels = df["Label"].isin(
    LABEL_MAPPING.keys()
)

invalid_label_rows = int(
    (~valid_labels).sum()
)

df = df.loc[valid_labels].copy()

labels = df["Label"].copy()


# =========================================================
# 5. SUPPRESSION DES CARACTERISTIQUES
# =========================================================

print("\n[3] Suppression des caracteristiques")

removed_features = [
    "Timestamp",
    "Dst Port"
]

X = df.drop(
    columns=["Label"] + removed_features
)

del df

for feature in removed_features:
    print("-", feature)

print("Caracteristiques restantes :", X.shape[1])


# =========================================================
# 6. TRAITEMENT DES VALEURS INVALIDES
# =========================================================

print("\n[4] Traitement des valeurs invalides")

X = X.apply(
    pd.to_numeric,
    errors="coerce"
)

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

valid_rows = X.notna().all(axis=1)

invalid_numeric_rows = int(
    (~valid_rows).sum()
)

X = X.loc[valid_rows].astype(np.float32)

labels = labels.loc[valid_rows]

# Verification apres conversion float32

finite_rows = pd.Series(
    np.isfinite(X.to_numpy()).all(axis=1),
    index=X.index
)

overflow_rows = int(
    (~finite_rows).sum()
)

X = X.loc[finite_rows]

labels = labels.loc[finite_rows]

valid_numeric_rows = len(X)

print(
    "Observations invalides supprimees :",
    invalid_numeric_rows + overflow_rows
)

print("Observations valides :", len(X))


# =========================================================
# 7. IDENTIFICATION DES PROFILS CONTRADICTOIRES
# =========================================================

print("\n[5] Analyse des profils contradictoires")

feature_columns = X.columns.tolist()

working = X.copy()

working["Label"] = labels

del X

# Une ligne par combinaison profil + label

unique_labeled = working.drop_duplicates(
    subset=feature_columns + ["Label"]
)

# Apres deduplication par profil + label,
# un profil encore repete possede plusieurs labels.

conflict_mask = unique_labeled.duplicated(
    subset=feature_columns,
    keep=False
)

conflict_records = unique_labeled.loc[
    conflict_mask
]

conflicting_profiles = len(
    conflict_records.drop_duplicates(
        subset=feature_columns
    )
)

print(
    "Profils contradictoires :",
    conflicting_profiles
)

print("\nLabels contradictoires :")

print(
    conflict_records["Label"].value_counts()
)

conflict_records.to_csv(
    RESULTS_DIR / "conflicting_profiles.csv",
    index=False
)


# =========================================================
# 8. DEDUPLICATION STRICTE
# =========================================================

print("\n[6] Deduplication stricte")

duplicate_rows = (
    len(working) - len(unique_labeled)
)

conflicting_unique_rows = int(
    conflict_mask.sum()
)

cleaned = unique_labeled.loc[
    ~conflict_mask
].copy()

del working
del unique_labeled

cleaned = cleaned.reset_index(drop=True)

print(
    "Doublons supprimes :",
    duplicate_rows
)

print(
    "Profils-labels contradictoires supprimes :",
    conflicting_unique_rows
)

print("Observations finales :", len(cleaned))


# =========================================================
# 9. DISTRIBUTION DES CLASSES
# =========================================================

print("\n[7] Distribution finale")

final_distribution = (
    cleaned["Label"]
    .value_counts()
)

class_report = pd.DataFrame({

    "original_count":
        pd.Series(initial_distribution),

    "cleaned_count":
        final_distribution

}).fillna(0).astype(int)

class_report["retained_percent"] = (

    100
    * class_report["cleaned_count"]
    / class_report["original_count"]
)

print(class_report.to_string())

class_report.to_csv(
    RESULTS_DIR / "class_distribution_v2.csv"
)


# =========================================================
# 10. AUDIT DES CARACTERISTIQUES CONSTANTES
# =========================================================

print("\n[8] Caracteristiques constantes")

unique_counts = cleaned[
    feature_columns
].nunique()

constant_features = unique_counts[
    unique_counts <= 1
].index.tolist()

print(
    "Nombre de caracteristiques constantes :",
    len(constant_features)
)

for feature in constant_features:
    print("-", feature)

# Leur suppression definitive sera decidee
# uniquement avec les partitions Train.


# =========================================================
# 11. ENCODAGE DES LABELS
# =========================================================

print("\n[9] Encodage des labels")

cleaned["Label"] = (
    cleaned["Label"]
    .map(LABEL_MAPPING)
    .astype(np.int64)
)


# =========================================================
# 12. VERIFICATIONS FINALES
# =========================================================

assert not cleaned.isna().any().any()

assert np.isfinite(
    cleaned[feature_columns].to_numpy()
).all()

assert not cleaned.duplicated(
    subset=feature_columns
).any()

assert set(cleaned["Label"].unique()) == {
    0, 1, 2
}

assert len(cleaned) == (
    original_rows
    - invalid_date_rows
    - invalid_label_rows
    - invalid_numeric_rows
    - overflow_rows
    - duplicate_rows
    - conflicting_unique_rows
)

print("[OK] Aucune valeur manquante")
print("[OK] Aucune valeur infinie")
print("[OK] Aucun profil duplique")
print("[OK] Aucun profil contradictoire")
print("[OK] Les trois classes sont presentes")
print("[OK] Bilan des suppressions coherent")


# =========================================================
# 13. SAUVEGARDE DU DATASET V2
# =========================================================

print("\n[10] Sauvegarde")

output_path = (
    OUTPUT_DIR / "cic_cleaned_v2.csv"
)

cleaned.to_csv(
    output_path,
    index=False
)

metadata = {

    "version": "V2",

    "source": str(INPUT_PATH),

    "feature_columns": feature_columns,

    "num_features": len(feature_columns),

    "label_mapping": LABEL_MAPPING,

    "num_classes": 3,

    "num_samples": len(cleaned),

    "removed_features": removed_features,

    "constant_features_audit":
        constant_features
}

with open(
    OUTPUT_DIR / "metadata.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metadata,
        f,
        indent=4
    )


# =========================================================
# 14. RAPPORT SCIENTIFIQUE
# =========================================================

elapsed = time.perf_counter() - start

report = {

    "version": "V2",

    "original_rows": original_rows,

    "invalid_dates_removed":
        invalid_date_rows,

    "invalid_labels_removed":
        invalid_label_rows,

    "invalid_numeric_rows_removed":
        invalid_numeric_rows + overflow_rows,

    "valid_numeric_rows":
        valid_numeric_rows,

    "duplicate_rows_removed":
        duplicate_rows,

    "conflicting_profiles":
        conflicting_profiles,

    "conflicting_unique_rows_removed":
        conflicting_unique_rows,

    "final_rows": len(cleaned),

    "retained_percent":
        100 * len(cleaned) / original_rows,

    "num_features":
        len(feature_columns),

    "class_distribution": {
        str(k): int(v)
        for k, v
        in final_distribution.items()
    },

    "removed_features":
        removed_features,

    "constant_features_audit":
        constant_features,

    "execution_time_seconds":
        elapsed
}

with open(
    RESULTS_DIR / "cleaning_report_v2.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        indent=4
    )


# =========================================================
# 15. RESUME FINAL
# =========================================================

print("\n" + "=" * 65)
print("RESUME NETTOYAGE V2")
print("=" * 65)

print("Dataset original :", original_rows)
print("Dataset nettoye :", len(cleaned))
print("Caracteristiques :", len(feature_columns))
print("Classes :", 3)

print("\nDistribution finale :")
print(final_distribution)

print(
    "\nTemps d'execution :",
    round(elapsed, 2),
    "secondes"
)

print("\n[OK] DATASET V2 SAUVEGARDE")
print("[OK] DATASET V1 CONSERVE")

print("Fichier :", output_path)
