
import torch
import time
import json
from pathlib import Path

from model import IDSModel, get_device

from data_utils import (
    load_partition,
    get_input_dim
)

from scaffold_optimizer import (
    initialize_control,
    clone_parameters,
    train_scaffold
)

ROOT = Path(__file__).resolve().parents[1]

torch.manual_seed(42)

device = get_device()

if device.type != "cuda":
    raise RuntimeError("GPU non disponible.")

torch.cuda.manual_seed_all(42)

print("=" * 65)
print("TEST DE L'ALGORITHME SCAFFOLD")
print("=" * 65)

print("Device :", device)
print("GPU :", torch.cuda.get_device_name(0))

# Initialisation du modele global

model = IDSModel(
    input_dim=get_input_dim(),
    num_classes=3
).to(device)

global_parameters = clone_parameters(model)

# Controles initialises a zero

global_control = initialize_control(model)
local_control = initialize_control(model)

# Donnees locales Agent 1

train_loader = load_partition(
    "agent_1_train",
    batch_size=1024,
    shuffle=True
)

print("\nAgent : 1")
print("Observations :", len(train_loader.dataset))
print("Local steps : 5")

start = time.perf_counter()

result = train_scaffold(
    model=model,
    train_loader=train_loader,
    global_parameters=global_parameters,
    global_control=global_control,
    local_control=local_control,
    device=device,
    local_steps=5,
    learning_rate=0.01
)

torch.cuda.synchronize()

elapsed = time.perf_counter() - start

# =========================================================
# VERIFICATION DES VARIATIONS
# =========================================================

delta_weights = result["delta_weights"]
delta_control = result["delta_control"]
new_control = result["new_local_control"]

assert len(delta_weights) == len(global_parameters)
assert len(delta_control) == len(global_control)

assert all(
    torch.isfinite(t).all()
    for t in delta_weights
)

assert all(
    torch.isfinite(t).all()
    for t in delta_control
)

weight_norm = torch.sqrt(
    sum(
        (t.double() ** 2).sum()
        for t in delta_weights
    )
).item()

control_norm = torch.sqrt(
    sum(
        (t.double() ** 2).sum()
        for t in delta_control
    )
).item()

assert weight_norm > 0
assert control_norm > 0

# Verification de l'equation Option II

for dw, dc, c_new, c_old, c in zip(
    delta_weights,
    delta_control,
    new_control,
    local_control,
    global_control
):

    expected_control = (
        c_old.cpu()
        - c.cpu()
        - dw / (5 * 0.01)
    )

    assert torch.allclose(
        c_new,
        expected_control,
        atol=1e-6,
        rtol=1e-5
    )

    assert torch.allclose(
        dc,
        c_new - c_old.cpu(),
        atol=1e-6,
        rtol=1e-5
    )

# =========================================================
# RESULTATS
# =========================================================

metrics = result["metrics"]

print("\n" + "=" * 65)
print("RESULTATS DU TEST SCAFFOLD")
print("=" * 65)

print("Loss :", metrics["train_loss"])

print(
    "Accuracy locale :",
    round(metrics["train_accuracy"] * 100, 2),
    "%"
)

print(
    "Observations traitees :",
    metrics["processed_samples"]
)

print(
    "Norme Delta W :",
    weight_norm
)

print(
    "Norme Delta C :",
    control_norm
)

print(
    "Temps d'execution :",
    round(elapsed, 4),
    "s"
)

report = {
    "algorithm": "SCAFFOLD",
    "agent": 1,
    "device": str(device),
    "local_steps": 5,
    "learning_rate": 0.01,
    "delta_weight_norm": weight_norm,
    "delta_control_norm": control_norm,
    "control_update_test": True,
    "metrics": metrics,
    "execution_time_seconds": elapsed
}

output = ROOT / "results/scaffold_test_report.json"

output.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(
    output,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        indent=4
    )

print("\n[OK] Mise a jour du modele local")
print("[OK] Mise a jour du controle local")
print("[OK] Calcul Delta W")
print("[OK] Calcul Delta C")
print("[OK] Equation SCAFFOLD Option II")
print("[OK] Execution sur GPU")

print("\n[OK] TEST SCAFFOLD REUSSI")
