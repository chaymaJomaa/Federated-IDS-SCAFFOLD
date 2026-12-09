
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import mutual_info_classif


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "normalized_v2"

RESULTS_DIR = ROOT / "results" / "feature_audit_v2"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

NUM_AGENTS = 3

CORRELATION_THRESHOLD = 0.99

SEED = 42

rng = np.random.default_rng(SEED)

start = time.perf_counter()

CLASS_NAMES = [
    "Benign",
    "FTP-BruteForce",
    "SSH-Bruteforce"
]

print("=" * 65)
print("AUDIT APPROFONDI DES CARACTERISTIQUES V2")
print("=" * 65)


# =========================================================
# 2. CHARGEMENT DU SCALER
# =========================================================

with np.load(
    DATA_DIR / "global_scaler.npz",
    allow_pickle=False
) as scaler:

    mask = ~scaler["constant_mask"]

    feature_names = (
        scaler["feature_names"][mask].tolist()
    )


# =========================================================
# 3. CHARGEMENT EXCLUSIF DES DONNEES TRAIN
# =========================================================

all_X = []
all_y = []

for agent_id in range(1, NUM_AGENTS + 1):

    path = DATA_DIR / f"agent_{agent_id}_train.npz"

    with np.load(
        path,
        allow_pickle=False
    ) as data:

        X_local = data["X"][:, mask]

        y_local = data["y"]

    all_X.append(X_local)

    all_y.append(y_local)

    print(
        f"Agent {agent_id} :",
        len(y_local),
        "observations"
    )

X = np.concatenate(all_X, axis=0)

y = np.concatenate(all_y, axis=0)

del all_X, all_y

assert np.isfinite(X).all()

assert X.shape == (433172, 67)

assert np.isin(y, [0, 1, 2]).all()

df = pd.DataFrame(
    X,
    columns=feature_names,
    copy=False
)

print("\nObservations Train :", len(y))

print("Caracteristiques actives :", X.shape[1])

print("[OK] Validation et Test non utilises")


# =========================================================
# 4. DETECTION DES COLONNES IDENTIQUES
# =========================================================

print("\n" + "=" * 65)
print("COLONNES IDENTIQUES")
print("=" * 65)

duplicates = []

for i in range(len(feature_names)):

    for j in range(i + 1, len(feature_names)):

        if np.array_equal(
            X[:, i],
            X[:, j]
        ):

            duplicates.append({
                "feature_1": feature_names[i],
                "feature_2": feature_names[j]
            })

            print(
                feature_names[i],
                "<=>",
                feature_names[j]
            )

duplicates_df = pd.DataFrame(
    duplicates,
    columns=["feature_1", "feature_2"]
)

duplicates_df.to_csv(
    RESULTS_DIR / "identical_features.csv",
    index=False
)

print(
    "Nombre de paires identiques :",
    len(duplicates)
)


# =========================================================
# 5. MATRICE DE CORRELATION
# =========================================================

print("\n" + "=" * 65)
print("CORRELATIONS ENTRE CARACTERISTIQUES")
print("=" * 65)

correlation = df.corr(method="pearson")

correlation.to_csv(
    RESULTS_DIR / "correlation_matrix.csv"
)

high_correlations = []

for i in range(len(feature_names)):

    for j in range(i + 1, len(feature_names)):

        value = float(
            correlation.iloc[i, j]
        )

        if abs(value) >= CORRELATION_THRESHOLD:

            high_correlations.append({

                "feature_1":
                    feature_names[i],

                "feature_2":
                    feature_names[j],

                "correlation":
                    value,

                "absolute_correlation":
                    abs(value)
            })

correlation_df = pd.DataFrame(

    high_correlations,

    columns=[
        "feature_1",
        "feature_2",
        "correlation",
        "absolute_correlation"
    ]

)

correlation_df = correlation_df.sort_values(
    "absolute_correlation",
    ascending=False
)

correlation_df.to_csv(
    RESULTS_DIR / "high_correlations.csv",
    index=False
)

print(
    correlation_df.head(30).to_string(
        index=False
    )
)

print(
    "\nNombre de paires fortement correlees :",
    len(high_correlations)
)


# =========================================================
# 6. DETECTION DES COLONNES QUASI CONSTANTES
# =========================================================

print("\n" + "=" * 65)
print("CARACTERISTIQUES QUASI CONSTANTES")
print("=" * 65)

feature_statistics = []

for i, name in enumerate(feature_names):

    values, counts = np.unique(

        X[:, i],

        return_counts=True

    )

    dominant_ratio = (
        counts.max() / len(y)
    )

    feature_statistics.append({

        "feature": name,

        "unique_values": len(values),

        "dominant_value_ratio":
            float(dominant_ratio),

        "quasi_constant":
            bool(dominant_ratio >= 0.99)
    })

statistics_df = pd.DataFrame(
    feature_statistics
)

statistics_df = statistics_df.sort_values(

    "dominant_value_ratio",

    ascending=False

)

statistics_df.to_csv(

    RESULTS_DIR / "feature_statistics.csv",

    index=False

)

print(

    statistics_df.head(15).to_string(
        index=False
    )

)


# =========================================================
# 7. POUVOIR DISCRIMINANT INDIVIDUEL
# =========================================================

print("\n" + "=" * 65)
print("POUVOIR DISCRIMINANT - AUC")
print("=" * 65)

auc_results = []

for class_id, class_name in enumerate(CLASS_NAMES):

    binary_labels = (
        y == class_id
    ).astype(np.int64)

    for i, feature in enumerate(feature_names):

        auc = roc_auc_score(

            binary_labels,

            X[:, i]

        )

        # Une AUC proche de zero peut egalement
        # indiquer une separation dans le sens inverse.

        discriminative_auc = max(

            auc,

            1.0 - auc

        )

        auc_results.append({

            "class": class_name,

            "feature": feature,

            "auc": float(auc),

            "discriminative_auc":
                float(discriminative_auc)

        })

auc_df = pd.DataFrame(
    auc_results
)

auc_df.to_csv(

    RESULTS_DIR / "individual_feature_auc.csv",

    index=False

)

for class_name in CLASS_NAMES:

    print("\nClasse :", class_name)

    top_features = (

        auc_df[
            auc_df["class"] == class_name
        ]

        .sort_values(
            "discriminative_auc",
            ascending=False
        )

        .head(10)

    )

    print(

        top_features[
            [
                "feature",
                "discriminative_auc"
            ]
        ].to_string(index=False)

    )


# =========================================================
# 8. INFORMATION MUTUELLE - VERSION OPTIMISEE
# =========================================================

print("\n" + "=" * 65)
print("INFORMATION MUTUELLE")
print("=" * 65)

MAX_SAMPLES_PER_CLASS = 5000

sample_indices = []

for class_id in range(3):

    indices = np.where(y == class_id)[0]

    selected = rng.choice(
        indices,
        size=min(
            len(indices),
            MAX_SAMPLES_PER_CLASS
        ),
        replace=False
    )

    sample_indices.extend(
        selected.tolist()
    )

sample_indices = np.asarray(
    sample_indices,
    dtype=np.int64
)

rng.shuffle(sample_indices)

X_sample = X[sample_indices].copy()

y_sample = y[sample_indices].astype(
    np.int64
)

print(
    "Observations utilisees pour MI :",
    len(y_sample)
)

print(
    "Distribution :",
    np.bincount(y_sample, minlength=3)
)

# Identification des variables discretes

discrete_mask = np.zeros(
    len(feature_names),
    dtype=bool
)

for i, name in enumerate(feature_names):

    unique_values = np.unique(X[:, i])

    if name == "Protocol" or len(unique_values) <= 10:

        discrete_mask[i] = True

        # Encodage entier pour eviter le warning

        _, encoded = np.unique(
            X_sample[:, i],
            return_inverse=True
        )

        X_sample[:, i] = encoded

print(
    "Variables discretes :",
    int(discrete_mask.sum())
)

print(
    "Variables continues :",
    int((~discrete_mask).sum())
)

# Calcul caracteristique par caracteristique
# pour suivre la progression

mi_scores = []

for i, name in enumerate(feature_names):

    print(
        f"[{i + 1}/{len(feature_names)}] "
        f"Analyse : {name}",
        flush=True
    )

    feature = X_sample[:, i:i+1]

    if discrete_mask[i]:
        feature = feature.astype(np.int64)

    score = mutual_info_classif(
        feature,
        y_sample,
        discrete_features=bool(
            discrete_mask[i]
        ),
        n_neighbors=3,
        random_state=SEED
    )[0]

    mi_scores.append(float(score))

    print(
        "  MI :",
        round(score, 6),
        flush=True
    )

mi_df = pd.DataFrame({

    "feature": feature_names,

    "mutual_information": mi_scores

})

mi_df = mi_df.sort_values(
    "mutual_information",
    ascending=False
)

mi_df.to_csv(
    RESULTS_DIR / "mutual_information.csv",
    index=False
)

print("\nTop 20 des caracteristiques :")

print(
    mi_df.head(20).to_string(index=False)
)

print("[OK] Information mutuelle calculee")


# =========================================================
# 9. CARACTERISTIQUES A EXAMINER
# =========================================================

print("\n" + "=" * 65)
print("CARACTERISTIQUES POTENTIELLEMENT DISCRIMINANTES")
print("=" * 65)

suspect_features = auc_df[

    auc_df["discriminative_auc"] >= 0.99

].sort_values(

    "discriminative_auc",

    ascending=False

)

suspect_features.to_csv(

    RESULTS_DIR / "features_to_review.csv",

    index=False

)

print(

    suspect_features.to_string(
        index=False
    )

)

print(

    "\nAttention : une AUC elevee ne prouve pas "

    "une fuite de donnees."

)


# =========================================================
# 10. RAPPORT FINAL
# =========================================================

elapsed = time.perf_counter() - start

report = {

    "version": "V2",

    "train_samples": len(y),

    "active_features": len(feature_names),

    "identical_feature_pairs":
        duplicates,

    "high_correlation_pairs_count":
        len(high_correlations),

    "correlation_threshold":
        CORRELATION_THRESHOLD,

    "quasi_constant_features":

        statistics_df.loc[
            statistics_df["quasi_constant"],
            "feature"
        ].tolist(),

    "highly_discriminative_features":

        suspect_features.to_dict(
            orient="records"
        ),

    "mutual_information_sample_size":
        len(y_sample),

    "validation_used": False,

    "test_used": False,

    "dataset_modified": False,

    "execution_time_seconds":
        elapsed
}

with open(

    RESULTS_DIR / "feature_audit_report.json",

    "w",

    encoding="utf-8"

) as f:

    json.dump(
        report,
        f,
        indent=4
    )

print("\n" + "=" * 65)
print("RESUME FINAL DE L'AUDIT")
print("=" * 65)

print("Observations Train :", len(y))

print("Caracteristiques :", len(feature_names))

print(
    "Paires identiques :",
    len(duplicates)
)

print(
    "Paires fortement correlees :",
    len(high_correlations)
)

print(
    "Caracteristiques quasi constantes :",
    int(statistics_df["quasi_constant"].sum())
)

print(
    "Relations classe-feature avec AUC >= 0.99 :",
    len(suspect_features)
)

print(
    "Temps :",
    round(elapsed, 2),
    "secondes"
)

print("\n[OK] AUDIT DES CARACTERISTIQUES TERMINE")

print("[OK] DATASET V2 NON MODIFIE")

print("[OK] VALIDATION NON UTILISEE")

print("[OK] TEST GLOBAL NON UTILISE")
