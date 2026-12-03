from pathlib import Path
from collections import Counter
import pandas as pd
import json

# Configuration
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(exist_ok=True)

CHUNK_SIZE = 100_000

# Recherche des fichiers CSV
csv_files = sorted(DATA_DIR.rglob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        "Aucun fichier CSV trouvé dans data/raw."
    )

print("=" * 65)
print("EXPLORATION DU DATASET CIC-IDS2018")
print("=" * 65)

print(f"\nNombre de fichiers CSV : {len(csv_files)}")

total_rows = 0
global_labels = Counter()
report = []

# Analyse des fichiers
for file in csv_files:

    print("\n" + "-" * 65)
    print(f"Fichier : {file.name}")
    print(f"Taille : {file.stat().st_size / 1024**2:.2f} Mo")

    file_rows = 0
    file_labels = Counter()

    # Lecture de l'en-tête
    header = pd.read_csv(file, nrows=0)
    columns = header.columns.str.strip().tolist()

    print(f"Nombre de colonnes : {len(columns)}")

    # Recherche de la colonne cible
    label_column = next(
        (
            col for col in header.columns
            if col.strip().lower() == "label"
        ),
        None
    )

    if label_column is None:
        print("ATTENTION : colonne Label absente.")
        continue

    # Lecture par blocs
    for chunk in pd.read_csv(
        file,
        usecols=[label_column],
        chunksize=CHUNK_SIZE,
        dtype="string"
    ):

        file_rows += len(chunk)

        labels = (
            chunk[label_column]
            .str.strip()
            .fillna("MISSING_LABEL")
        )

        file_labels.update(labels.tolist())

    total_rows += file_rows
    global_labels.update(file_labels)

    print(f"Nombre de lignes : {file_rows:,}")

    print("\nDistribution des classes :")

    for label, count in file_labels.most_common():
        print(f"  {label}: {count:,}")

    report.append({
        "file": str(file.relative_to(DATA_DIR)),
        "rows": file_rows,
        "columns_count": len(columns),
        "columns": columns,
        "labels": dict(file_labels)
    })

# Résumé global
print("\n" + "=" * 65)
print("RESUME GLOBAL DU DATASET")
print("=" * 65)

print(f"Nombre de fichiers analysés : {len(report)}")
print(f"Nombre total de lignes : {total_rows:,}")
print(f"Nombre de labels distincts : {len(global_labels)}")

for label, count in global_labels.most_common():

    percentage = (
        count / total_rows * 100
        if total_rows else 0
    )

    print(
        f"{label:35s} "
        f"{count:12,} "
        f"({percentage:.4f} %)"
    )

# Sauvegarde des résultats
output = {
    "csv_files_found": len(csv_files),
    "files_analyzed": len(report),
    "total_rows": total_rows,
    "labels_count": len(global_labels),
    "class_distribution": dict(global_labels),
    "files": report
}

with open(
    RESULTS_DIR / "dataset_exploration.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(output, f, indent=4, ensure_ascii=False)

# Sauvegarde de la distribution
distribution = pd.DataFrame(
    global_labels.most_common(),
    columns=["Label", "Count"]
)

if total_rows:
    distribution["Percentage"] = (
        distribution["Count"] / total_rows * 100
    )

distribution.to_csv(
    RESULTS_DIR / "class_distribution.csv",
    index=False
)

print("\nRésultats sauvegardés dans results/")
print("Exploration terminée.")