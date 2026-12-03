
import gc
import json
from pathlib import Path

import numpy as np
import torch

from model import IDSModel

from data_utils import get_input_dim

from scaffold_optimizer import (
    clone_parameters,
    initialize_control
)

from scaffold_client import (
    ScaffoldClient,
    tensors_to_numpy
)

ROOT = Path(__file__).resolve().parents[1]

torch.manual_seed(42)

print("=" * 65)
print("TEST DES TROIS AGENTS IDS SCAFFOLD")
print("=" * 65)

# Initialisation d'un modele global commun

global_model = IDSModel(
    input_dim=get_input_dim(),
    num_classes=3
)

global_weights = clone_parameters(
    global_model
)

global_control = initialize_control(
    global_model
)

server_parameters = tensors_to_numpy(
    global_weights + global_control
)

test_results = []

for agent_id in (1, 2, 3):

    print("\n" + "=" * 65)

    print(f"TEST AGENT IDS {agent_id}")

    client = ScaffoldClient(
        agent_id=agent_id
    )

    properties = client.get_properties({})

    assert properties["agent_id"] == agent_id

    # Simulation des instructions du serveur

    config = {
        "server_round": 1,
        "local_steps": 5,
        "learning_rate": 0.01
    }

    updates, num_examples, metrics = client.fit(
        server_parameters,
        config
    )

    expected_tensors = (
        2 * client.n_tensors
    )

    assert len(updates) == expected_tensors

    assert num_examples == client.train_size

    assert all(
        np.isfinite(a).all()
        for a in updates
    )

    assert metrics["delta_weight_norm"] > 0

    assert metrics["delta_control_norm"] > 0

    # Verification de l'identite SCAFFOLD
    # au premier round

    for dw, dc in zip(
        updates[:client.n_tensors],
        updates[client.n_tensors:]
    ):

        assert np.allclose(
            dc,
            -dw / (5 * 0.01),
            atol=1e-6,
            rtol=1e-5
        )

    # Evaluation du modele global initial

    val_loss, val_size, val_metrics = (
        client.evaluate(
            server_parameters,
            {}
        )
    )

    assert np.isfinite(val_loss)

    assert val_size == client.val_size

    # Verification de la persistance du controle

    old_control = [
        c.clone()
        for c in client.local_control
    ]

    assert any(
        torch.count_nonzero(c).item() > 0
        for c in old_control
    )

    # Simulation d'un second round pour
    # verifier la persistance du controle local.

    config["server_round"] = 2

    updates2, _, metrics2 = client.fit(
        server_parameters,
        config
    )

    assert client.last_round == 2

    for previous, current, dc in zip(
        old_control,
        client.local_control,
        updates2[client.n_tensors:]
    ):

        assert np.allclose(
            current.numpy() - previous.numpy(),
            dc,
            atol=1e-6,
            rtol=1e-5
        )

    test_results.append({
        "agent_id": agent_id,
        "properties": properties,
        "first_round": metrics,
        "second_round": metrics2,
        "validation_loss": val_loss,
        "validation_metrics": val_metrics,
        "test_passed": True
    })

    print(
        f"\n[OK] AGENT {agent_id} VALIDE"
    )

    del client

    gc.collect()

    torch.cuda.empty_cache()

# Sauvegarde du rapport

output = ROOT / "results" / "clients_test_report.json"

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
        test_results,
        f,
        indent=4
    )

print("\n" + "=" * 65)
print("RESUME FINAL")
print("=" * 65)

print("Agent IDS 1 : OK")
print("Agent IDS 2 : OK")
print("Agent IDS 3 : OK")
print("Entrainement SCAFFOLD : OK")
print("Calcul Delta W : OK")
print("Calcul Delta C : OK")
print("Evaluation locale : OK")
print("Persistance des controles : OK")
print("GPU : OK")

print("\n[OK] TROIS AGENTS IDS VALIDES")
