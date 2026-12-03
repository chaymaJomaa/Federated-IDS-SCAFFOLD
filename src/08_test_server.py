
import numpy as np

from types import SimpleNamespace

from flwr.common import (
    FitRes,
    Status,
    Code,
    ndarrays_to_parameters,
    parameters_to_ndarrays
)

from scaffold_strategy import ScaffoldStrategy


print("=" * 65)
print("TEST DE L'AGREGATION SCAFFOLD")
print("=" * 65)

# Tester plusieurs nombres d'agents

for num_agents in (2, 3, 4):

    print(
        f"\nTest avec {num_agents} agents"
    )

    strategy = ScaffoldStrategy(
        num_agents=num_agents,
        local_steps=5,
        local_lr=0.01,
        global_lr=1.0
    )

    # Eviter d'ecraser les fichiers
    # du futur entrainement reel.

    strategy.save_checkpoint = lambda r: None
    strategy.save_history = lambda: None

    initial_weights = [
        a.copy()
        for a in strategy.global_weights
    ]

    initial_control = [
        a.copy()
        for a in strategy.global_control
    ]

    results = []

    all_dw = []
    all_dc = []

    for agent_id in range(
        1, num_agents + 1
    ):

        delta_weights = [

            np.full_like(
                w,
                agent_id * 0.001
            )

            for w in initial_weights
        ]

        delta_controls = [

            np.full_like(
                c,
                agent_id * 0.002
            )

            for c in initial_control
        ]

        all_dw.append(delta_weights)
        all_dc.append(delta_controls)

        client_proxy = SimpleNamespace(
            cid=f"agent_{agent_id}"
        )

        fit_res = FitRes(

            status=Status(
                code=Code.OK,
                message="OK"
            ),

            parameters=ndarrays_to_parameters(
                delta_weights
                + delta_controls
            ),

            # Effectifs differents pour verifier
            # que l'agregation reste uniforme.

            num_examples=1000 * agent_id,

            metrics={

                "agent_id": agent_id,

                "round": 1,

                "train_loss": 0.5,

                "train_accuracy": 0.8
            }
        )

        results.append(
            (client_proxy, fit_res)
        )

    aggregated, metrics = (
        strategy.aggregate_fit(
            server_round=1,
            results=results,
            failures=[]
        )
    )

    arrays = parameters_to_ndarrays(
        aggregated
    )

    n = strategy.n_tensors

    new_weights = arrays[:n]
    new_control = arrays[n:]

    # Verification de l'equation des poids

    for j in range(n):

        expected = initial_weights[j] + np.mean(
            [dw[j] for dw in all_dw],
            axis=0
        )

        assert np.allclose(

            new_weights[j],

            expected,

            atol=1e-6,

            rtol=1e-5
        )

    # Verification de l'equation des controles

    for j in range(n):

        expected = initial_control[j] + np.mean(
            [dc[j] for dc in all_dc],
            axis=0
        )

        assert np.allclose(

            new_control[j],

            expected,

            atol=1e-6,

            rtol=1e-5
        )

    print("[OK] Agregation uniforme Delta W")
    print("[OK] Agregation uniforme Delta C")

    # Test de rejet d'un round incomplet

    try:

        strategy.aggregate_fit(
            server_round=2,
            results=results[:-1],
            failures=[]
        )

    except RuntimeError:

        print("[OK] Round incomplet rejete")

    else:

        raise AssertionError(
            "Round incomplet accepte."
        )

    print(
        f"[OK] SCAFFOLD fonctionne "
        f"avec {num_agents} agents"
    )


print("\n" + "=" * 65)
print("RESUME FINAL")
print("=" * 65)

print("Configuration 2 agents : OK")
print("Configuration 3 agents : OK")
print("Configuration 4 agents : OK")
print("Agregation des poids : OK")
print("Agregation des controles : OK")
print("Participation complete : OK")

print("\n[OK] SERVEUR SCAFFOLD VALIDE")
