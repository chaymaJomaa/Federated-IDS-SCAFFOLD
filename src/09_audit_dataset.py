
from pathlib import Path
import json

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "cic.csv"

RESULTS_DIR = ROOT / "results" / "audit_v2"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

print("=" * 65)
print("AUDIT SCIENTIFIQUE DU DATASET CIC-IDS2018")
print("=" * 65)

# 1. Chargement du fichier original

df = pd.read_csv(DATA_PATH, low_memory=False)

df.columns = df.columns.str.strip()

print("\n[1] Dimensions originales")

print("Observations :", len(df))
print("Colonnes :", len(df.columns))

print("\nDistribution des classes :")

print(df["Label"].value_counts())

# 2. Verification des dates

print("\n[2] Dates presentes")

if "Timestamp" in df.columns:

    dates = (
        df["Timestamp"]
        .astype(str)
        .str.split()
        .str[0]
        .value_counts()
    )

    print(dates)

# 3. Recherche de valeurs manquantes

print("\n[3] Valeurs manquantes")

missing = df.isna().sum()

print(missing[missing > 0])

# 4. Preparation des caracteristiques

labels = df["Label"].astype(str).str.strip()

X = df.drop(
    columns=["Label", "Timestamp"],
    errors="ignore"
)

X = X.apply(
    pd.to_numeric,
    errors="coerce"
)

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

valid = X.notna().all(axis=1)

X = X.loc[valid].astype(np.float32)

labels = labels.loc[valid]

print("\n[4] Observations valides :", len(X))

# 5. Identification des profils identiques

print("\n[5] Analyse des doublons")

profile_hash = pd.util.hash_pandas_object(
    X,
    index=False
)

audit = pd.DataFrame({
    "profile": profile_hash,
    "label": labels
})

class_report = audit.groupby("label").agg(
    observations=("profile", "size"),
    unique_profiles=("profile", "nunique")
)

class_report["repeated_profiles"] = (
    class_report["observations"]
    - class_report["unique_profiles"]
)

class_report["repetition_percent"] = (
    100
    * class_report["repeated_profiles"]
    / class_report["observations"]
)

print(class_report.to_string())

class_report.to_csv(
    RESULTS_DIR / "duplicate_analysis.csv"
)

# 6. Profils contradictoires

print("\n[6] Profils avec plusieurs labels")

label_counts = (
    audit.groupby("profile")["label"]
    .nunique()
)

conflicts = label_counts[
    label_counts > 1
].index

conflicting_rows = audit[
    audit["profile"].isin(conflicts)
]

print("Profils contradictoires :", len(conflicts))

print(
    "Observations concernees :",
    len(conflicting_rows)
)

print(
    conflicting_rows["label"].value_counts()
)

# 7. Analyse du port de destination

print("\n[7] Analyse des ports")

if "Dst Port" in X.columns:

    port_analysis = pd.DataFrame({
        "Label": labels,
        "Dst Port": X["Dst Port"]
    })

    port_distribution = (
        port_analysis
        .groupby("Label")["Dst Port"]
        .value_counts(normalize=True)
        .groupby(level=0)
        .head(10)
    )

    print(port_distribution.to_string())

    port_distribution.to_csv(
        RESULTS_DIR / "port_analysis.csv"
    )

# 8. Caracteristiques constantes

print("\n[8] Caracteristiques constantes")

unique_values = X.nunique()

constant_features = unique_values[
    unique_values <= 1
].index.tolist()

print("Nombre :", len(constant_features))

for feature in constant_features:

    print("-", feature)

# 9. Caracteristiques fortement correlees
# avec les indicateurs de classe

print("\n[9] Correlations par classe")

correlation_results = []

for label in sorted(labels.unique()):

    binary_target = (
        labels == label
    ).astype(np.float32)

    correlations = (
        X.corrwith(binary_target)
        .abs()
        .dropna()
        .sort_values(ascending=False)
    )

    print(f"\nClasse : {label}")

    print(
        correlations.head(10).to_string()
    )

    for feature, value in correlations.items():

        correlation_results.append({
            "class": label,
            "feature": feature,
            "absolute_correlation": float(value)
        })

pd.DataFrame(
    correlation_results
).to_csv(
    RESULTS_DIR / "feature_correlations.csv",
    index=False
)

# 10. Simulation de la deduplication stricte

print("\n[10] Simulation du nettoyage V2")

strict = audit[
    ~audit["profile"].isin(conflicts)
].drop_duplicates(
    subset=["profile"]
)

print("Avant :", len(audit))
print("Apres :", len(strict))

print("\nDistribution apres deduplication :")

print(strict["label"].value_counts())

# 11. Sauvegarde du rapport

report = {
    "original_rows": int(len(df)),
    "valid_rows": int(len(X)),
    "unique_profiles": int(
        audit["profile"].nunique()
    ),
    "conflicting_profiles": int(len(conflicts)),
    "conflicting_rows": int(len(conflicting_rows)),
    "strict_cleaning_rows": int(len(strict)),
    "constant_features": constant_features,
    "class_distribution_after_deduplication": {
        str(k): int(v)
        for k, v in
        strict["label"].value_counts().items()
    }
}

with open(
    RESULTS_DIR / "audit_report.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        indent=4
    )

print("\n" + "=" * 65)
print("[OK] AUDIT TERMINE")
print("Aucune modification du dataset original.")
print("=" * 65)
