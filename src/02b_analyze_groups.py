
from pathlib import Path
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data/processed/cic_cleaned.csv"
RESULTS_DIR = ROOT / "results"

CLASS_NAMES = {
    0: "Benign",
    1: "FTP-BruteForce",
    2: "SSH-Bruteforce"
}

print("Chargement du dataset nettoyé...")

df = pd.read_csv(DATA_FILE, dtype="float32")
df["Label"] = df["Label"].astype("int8")

features = [
    col for col in df.columns
    if col != "Label"
]

print("Identification des profils identiques...")

df["Group_ID"] = pd.util.hash_pandas_object(
    df[features],
    index=False
)

results = []

print("\n" + "=" * 60)
print("ANALYSE DES GROUPES PAR CLASSE")
print("=" * 60)

for class_id, class_name in CLASS_NAMES.items():

    subset = df.loc[df["Label"] == class_id]

    group_sizes = subset["Group_ID"].value_counts()

    total = len(subset)
    unique = len(group_sizes)
    largest = int(group_sizes.max())

    result = {
        "class": class_name,
        "total_rows": total,
        "unique_groups": unique,
        "largest_group": largest,
        "largest_group_percentage": round(
            largest / total * 100, 4
        )
    }

    results.append(result)

    print(f"\nClasse : {class_name}")
    print(f"Observations : {total:,}")
    print(f"Groupes uniques : {unique:,}")
    print(f"Plus grand groupe : {largest:,}")
    print(
        f"Poids du plus grand groupe : "
        f"{result['largest_group_percentage']} %"
    )

# Groupes contenant plusieurs classes

conflicts = (
    df.groupby("Group_ID")["Label"]
    .nunique()
)

mixed_groups = int((conflicts > 1).sum())

report = {
    "total_rows": len(df),
    "total_unique_groups": int(
        df["Group_ID"].nunique()
    ),
    "mixed_label_groups": mixed_groups,
    "classes": results
}

RESULTS_DIR.mkdir(exist_ok=True)

with open(
    RESULTS_DIR / "group_analysis.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(report, f, indent=4)

print("\n" + "=" * 60)
print("Groupes uniques :", report["total_unique_groups"])
print("Groupes avec labels différents :", mixed_groups)
print("[OK] ANALYSE TERMINÉE")
