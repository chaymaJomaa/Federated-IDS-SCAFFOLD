
from pathlib import Path
import json

import torch
import torch.nn as nn

from model import (
    IDSModel,
    get_device,
    count_parameters
)

from data_utils import (
    load_partition,
    get_input_dim
)

# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
LEARNING_RATE = 0.01
BATCH_SIZE = 1024

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = get_device()

input_dim = get_input_dim()

print("=" * 65)
print("TEST DU MODELE MLP - SCAFFOLD")
print("=" * 65)

# =========================================================
# 2. VERIFICATION DU GPU
# =========================================================

print("\n[1] Verification GPU")

print("PyTorch :", torch.__version__)
print("CUDA disponible :", torch.cuda.is_available())
print("Device :", device)

if device.type != "cuda":
    raise RuntimeError("GPU CUDA non disponible.")

gpu_name = torch.cuda.get_device_name(0)

print("GPU :", gpu_name)

torch.cuda.reset_peak_memory_stats()

# =========================================================
# 3. INITIALISATION DU MODELE
# =========================================================

print("\n[2] Initialisation du modele")

model = IDSModel(
    input_dim=input_dim,
    num_classes=3
).to(device)

print(model)

parameters = count_parameters(model)

print("Entrees :", input_dim)
print("Sorties : 3")
print("Parametres entrainables :", parameters)

# =========================================================
# 4. CHARGEMENT DES DONNEES LOCALES
# =========================================================

print("\n[3] Chargement des donnees Agent 1")

train_loader = load_partition(
    "agent_1_train",
    batch_size=BATCH_SIZE,
    shuffle=True
)

X_batch, y_batch = next(iter(train_loader))

X_batch = X_batch.to(
    device,
    non_blocking=True
)

y_batch = y_batch.to(
    device,
    non_blocking=True
)

print("Dimensions X :", X_batch.shape)
print("Dimensions y :", y_batch.shape)
print("Device X :", X_batch.device)
print("Device modele :", next(model.parameters()).device)

# =========================================================
# 5. VARIABLES DE CONTROLE SCAFFOLD
# =========================================================

print("\n[4] Variables de controle SCAFFOLD")

# Controle global du serveur : c

global_control = [
    torch.zeros_like(p)
    for p in model.parameters()
]

# Controle local de l'agent : c_i

local_control = [
    torch.zeros_like(p)
    for p in model.parameters()
]

print("Tenseurs de controle global :", len(global_control))
print("Tenseurs de controle local :", len(local_control))

print("[OK] Variables initialisees a zero.")

# =========================================================
# 6. PROPAGATION AVANT
# =========================================================

print("\n[5] Forward Pass")

model.train()

logits = model(X_batch)

assert logits.shape == (len(X_batch), 3)
assert torch.isfinite(logits).all()

print("Dimensions sortie :", logits.shape)

print("[OK] Forward Pass valide.")

# =========================================================
# 7. CALCUL DE LA LOSS
# =========================================================

print("\n[6] Calcul de la Loss")

criterion = nn.CrossEntropyLoss()

loss = criterion(logits, y_batch)

assert torch.isfinite(loss)

print("Loss initiale :", loss.item())

# =========================================================
# 8. RETROPROPAGATION
# =========================================================

print("\n[7] Backward Pass")

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=LEARNING_RATE
)

optimizer.zero_grad()

loss.backward()

for name, parameter in model.named_parameters():

    assert parameter.grad is not None

    assert torch.isfinite(
        parameter.grad
    ).all(), f"Gradient invalide : {name}"

print("[OK] Gradients calcules sur GPU.")

# =========================================================
# 9. TEST DE LA CORRECTION SCAFFOLD
# =========================================================

print("\n[8] Correction SCAFFOLD")

# Controles non nuls synthetiques pour verifier
# que la correction fonctionne reellement.
# Ils ne constituent pas un etat federe entraine.

global_control = [
    torch.full_like(p, 0.002)
    for p in model.parameters()
]

local_control = [
    torch.full_like(p, 0.001)
    for p in model.parameters()
]

old_parameters = [
    p.detach().clone()
    for p in model.parameters()
]

with torch.no_grad():

    for p, c, c_i in zip(
        model.parameters(),
        global_control,
        local_control
    ):

        original_gradient = p.grad.clone()

        # Equation SCAFFOLD :
        # gradient_corrige = gradient - c_i + c

        expected_gradient = (
            original_gradient - c_i + c
        )

        p.grad.add_(c - c_i)

        assert torch.allclose(
            p.grad,
            expected_gradient,
            atol=1e-6,
            rtol=1e-5
        )

        assert torch.isfinite(p.grad).all()

corrected_gradients = [
    p.grad.detach().clone()
    for p in model.parameters()
]

print("[OK] Correction des gradients validee.")

optimizer.step()

for p, old, grad in zip(
    model.parameters(),
    old_parameters,
    corrected_gradients
):

    expected_parameter = (
        old - LEARNING_RATE * grad
    )

    assert torch.allclose(
        p,
        expected_parameter,
        atol=1e-6,
        rtol=1e-5
    )

assert any(
    not torch.equal(p, old)
    for p, old in zip(
        model.parameters(),
        old_parameters
    )
)

print("[OK] Mise a jour SGD corrigee validee.")

# =========================================================
# 10. TEST DE PREDICTION
# =========================================================

print("\n[9] Test de prediction")

model.eval()

with torch.no_grad():

    logits = model(X_batch)

    probabilities = torch.softmax(
        logits,
        dim=1
    )

    predictions = probabilities.argmax(
        dim=1
    )

assert torch.isfinite(probabilities).all()

assert torch.allclose(
    probabilities.sum(dim=1),
    torch.ones(
        len(X_batch),
        device=device
    ),
    atol=1e-5
)

print("Predictions :", predictions[:10].cpu().tolist())
print("Labels reels :", y_batch[:10].cpu().tolist())

print("[OK] Prediction validee.")

# =========================================================
# 11. MEMOIRE GPU
# =========================================================

torch.cuda.synchronize()

peak_memory = (
    torch.cuda.max_memory_allocated()
    / 1024**2
)

print("\n[10] Utilisation GPU")

print("GPU :", gpu_name)

print(
    "Memoire maximale PyTorch :",
    round(peak_memory, 2),
    "Mo"
)

# =========================================================
# 12. RAPPORT FINAL
# =========================================================

report = {
    "model": "MLP",
    "algorithm": "SCAFFOLD",
    "input_features": input_dim,
    "output_classes": 3,
    "trainable_parameters": parameters,
    "optimizer": "SGD",
    "learning_rate": LEARNING_RATE,
    "batch_size": BATCH_SIZE,
    "device": str(device),
    "gpu": gpu_name,
    "initial_loss": loss.item(),
    "peak_gpu_memory_mb": round(peak_memory, 2),
    "forward_test": True,
    "backward_test": True,
    "scaffold_correction_test": True,
    "parameter_update_test": True,
    "prediction_test": True
}

with open(
    RESULTS_DIR / "model_test_report.json",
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
print("RESUME FINAL")
print("=" * 65)

print("Architecture : MLP")
print("Algorithme FL cible : SCAFFOLD")
print("Entrees :", input_dim)
print("Sorties : 3")
print("Parametres :", parameters)
print("Device :", device)
print("Forward Pass : OK")
print("Backward Pass : OK")
print("Correction SCAFFOLD : OK")
print("Mise a jour des parametres : OK")
print("Prediction : OK")

print("\n[OK] MODELE PRET POUR SCAFFOLD")
