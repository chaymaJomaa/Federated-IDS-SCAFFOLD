
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "normalized_v2"

RESULTS_DIR = ROOT / "results" / "class_weights_v2"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NUM_AGENTS = 3
NUM_CLASSES = 3

ALPHA = 0.5

LABEL_NAMES = {
    0: "Benign",
    1: "FTP-BruteForce",
    2: "SSH-Bruteforce"
}

print("=" * 65)
print("GESTION DU DESEQUILIBRE DES CLASSES - V2")
print("=" * 65)


# =========================================================
# 2. CALCUL DES EFFECTIFS LOCAUX
# =========================================================

print("\n[1] Distribution locale Train")

local_counts = []

for agent_id in range(1, NUM_AGENTS + 1):

    path = (
        DATA_DIR
        / f"agent_{agent_id}_train.npz"
    )

    with np.load(
        path,
        allow_pickle=False
    ) as data:

        y = data["y"]

    assert np.isin(y, [0, 1, 2]).all()

    counts = np.bincount(
        y,
        minlength=NUM_CLASSES
    )

    assert np.all(counts > 0)

    local_counts.append(counts)

    print(f"\nAgent {agent_id}")

    for class_id in range(NUM_CLASSES):

        print(
            LABEL_NAMES[class_id],
            ":",
            counts[class_id]
        )


# =========================================================
# 3. AGREGATION DES EFFECTIFS
# =========================================================

print("\n[2] Distribution globale Train")

global_counts = np.sum(
    local_counts,
    axis=0
)

total_samples = int(
    global_counts.sum()
)

assert total_samples == 433172

assert np.all(global_counts > 0)

frequencies = (
    global_counts / total_samples
)

for class_id in range(NUM_CLASSES):

    print(
        LABEL_NAMES[class_id],
        ":",
        global_counts[class_id],
        "|",
        round(
            frequencies[class_id] * 100,
            6
        ),
        "%"
    )

print("Total Train :", total_samples)


# =========================================================
# 4. CALCUL DES POIDS CLASSIQUES
# =========================================================

print("\n[3] Poids inverses classiques")

inverse_weights = (

    total_samples
    / (NUM_CLASSES * global_counts)

)

for class_id in range(NUM_CLASSES):

    print(
        LABEL_NAMES[class_id],
        ":",
        round(
            inverse_weights[class_id],
            6
        )
    )


# =========================================================
# 5. PONDERATION PAR RACINE CARREE
# =========================================================

print("\n[4] Ponderation retenue")

raw_weights = inverse_weights ** ALPHA

# Normalisation des poids :
# moyenne arithmetique egale a 1.

class_weights = (
    raw_weights / raw_weights.mean()
).astype(np.float32)

assert len(class_weights) == NUM_CLASSES

assert np.isfinite(class_weights).all()

assert np.all(class_weights > 0)

assert np.isclose(
    class_weights.mean(),
    1.0,
    atol=1e-6
)

for class_id in range(NUM_CLASSES):

    print(
        LABEL_NAMES[class_id],
        ":",
        float(class_weights[class_id])
    )

print(
    "Moyenne des poids :",
    float(class_weights.mean())
)

print(
    "Rapport poids maximum/minimum :",
    float(
        class_weights.max()
        / class_weights.min()
    )
)


# =========================================================
# 6. SAUVEGARDE DES POIDS
# =========================================================

np.save(
    DATA_DIR / "class_weights.npy",
    class_weights
)

print("\n[OK] Poids sauvegardes")


# =========================================================
# 7. TEST DE LA FONCTION DE PERTE SUR GPU
# =========================================================

print("\n[5] Test CrossEntropyLoss sur GPU")

if not torch.cuda.is_available():

    raise RuntimeError(
        "GPU CUDA non disponible."
    )

device = torch.device("cuda")

weights_tensor = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=device
)

criterion_weighted = nn.CrossEntropyLoss(
    weight=weights_tensor,
    reduction="none"
)

criterion_standard = nn.CrossEntropyLoss(
    reduction="none"
)

# Trois predictions identiques.
# Chaque observation possede un label different.
# Cela permet d'isoler l'effet des poids.

logits = torch.zeros(
    (3, NUM_CLASSES),
    dtype=torch.float32,
    device=device,
    requires_grad=True
)

labels = torch.tensor(
    [0, 1, 2],
    dtype=torch.long,
    device=device
)

standard_losses = criterion_standard(
    logits,
    labels
)

weighted_losses = criterion_weighted(
    logits,
    labels
)

assert torch.isfinite(
    weighted_losses
).all()

assert torch.allclose(

    weighted_losses,

    standard_losses
    * weights_tensor[labels],

    atol=1e-6

)

print("\nComparaison des pertes :")

for class_id in range(NUM_CLASSES):

    print(
        LABEL_NAMES[class_id],
        "| Standard :",
        round(
            standard_losses[class_id].item(),
            6
        ),
        "| Ponderee :",
        round(
            weighted_losses[class_id].item(),
            6
        )
    )

# Reduction fixe par nombre d'observations.
# Elle conserve l'effet de la ponderation
# meme lorsque les classes sont tres rares.

loss = weighted_losses.mean()

loss.backward()

assert logits.grad is not None

assert torch.isfinite(
    logits.grad
).all()

gradient_norms = logits.grad.norm(
    dim=1
)

assert (
    gradient_norms[1]
    > gradient_norms[2]
    > gradient_norms[0]
)

print("\n[OK] CrossEntropyLoss ponderee")

print("[OK] Retropropagation validee")

print("[OK] Gradients finis")

print("[OK] Classe FTP davantage penalisee")

print("[OK] Execution sur GPU")


# =========================================================
# 8. RAPPORT SCIENTIFIQUE
# =========================================================

distribution = pd.DataFrame({

    "class_id": list(range(NUM_CLASSES)),

    "class_name": [
        LABEL_NAMES[i]
        for i in range(NUM_CLASSES)
    ],

    "train_count": global_counts,

    "frequency": frequencies,

    "inverse_weight": inverse_weights,

    "selected_weight": class_weights

})

distribution.to_csv(

    RESULTS_DIR / "class_weights_report.csv",

    index=False

)

report = {

    "version": "V2",

    "algorithm": "SCAFFOLD",

    "weighting_method":
        "Square root inverse frequency",

    "alpha": ALPHA,

    "num_agents": NUM_AGENTS,

    "train_samples": total_samples,

    "global_class_counts":
        global_counts.tolist(),

    "class_weights":
        class_weights.tolist(),

    "local_class_counts": [
        c.tolist()
        for c in local_counts
    ],

    "weight_source":
        "Training partitions only",

    "synthetic_data_generated": False,

    "gpu_test": True,

    "weighted_loss_test": True,

    "backward_test": True

}

with open(

    RESULTS_DIR / "class_weights_report.json",

    "w",

    encoding="utf-8"

) as f:

    json.dump(
        report,
        f,
        indent=4
    )


# =========================================================
# 9. RESUME FINAL
# =========================================================

print("\n" + "=" * 65)

print("RESUME GESTION DU DESEQUILIBRE V2")

print("=" * 65)

print("Observations Train :", total_samples)

print("Classes :", NUM_CLASSES)

print("Methode : Square Root Inverse Frequency")

print("Alpha :", ALPHA)

print("Poids :", class_weights.tolist())

print("Device :", device)

print("Donnees synthetiques : Non")

print("CrossEntropyLoss ponderee : OK")

print("Backward Pass : OK")

print("\n[OK] PONDERATION V2 VALIDEE")

print("[OK] PRET POUR INTEGRATION SCAFFOLD")
