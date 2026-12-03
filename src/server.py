
from pathlib import Path
import argparse
import time
import json

import flwr as fl
import pandas as pd

from scaffold_strategy import ScaffoldStrategy


ROOT = Path(__file__).resolve().parents[1]


def main():

    parser = argparse.ArgumentParser(
        description="Serveur Flower SCAFFOLD"
    )

    parser.add_argument(
        "--num-agents",
        type=int,
        default=3
    )

    parser.add_argument(
        "--rounds",
        type=int,
        default=20
    )

    parser.add_argument(
        "--local-steps",
        type=int,
        default=250
    )

    parser.add_argument(
        "--local-lr",
        type=float,
        default=0.01
    )

    parser.add_argument(
        "--global-lr",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--address",
        type=str,
        default="127.0.0.1:8080"
    )

    args = parser.parse_args()

    if args.rounds <= 0:
        raise ValueError(
            "Nombre de rounds invalide."
        )

    print("=" * 65)
    print("FEDERATED IDS - SERVEUR CENTRAL")
    print("=" * 65)

    print("Flower :", fl.__version__)
    print("Algorithme : SCAFFOLD")
    print("Adresse :", args.address)
    print("Agents attendus :", args.num_agents)
    print("Rounds :", args.rounds)
    print("Local steps :", args.local_steps)

    strategy = ScaffoldStrategy(

        num_agents=args.num_agents,

        local_steps=args.local_steps,

        local_lr=args.local_lr,

        global_lr=args.global_lr
    )

    config = fl.server.ServerConfig(

        num_rounds=args.rounds,

        round_timeout=600.0
    )

    start = time.perf_counter()

    print("\nDemarrage du serveur Flower...")

    print(
        f"En attente de "
        f"{args.num_agents} agents IDS."
    )

    fl.server.start_server(

        server_address=args.address,

        config=config,

        strategy=strategy
    )

    elapsed = time.perf_counter() - start

    results_dir = ROOT / "results"

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Sauvegarde des metriques par round

    if strategy.history:

        rows = []

        for record in strategy.history:

            rows.append({

                key: value

                for key, value in record.items()

                if not isinstance(
                    value, (list, dict)
                )
            })

        df = pd.DataFrame(rows)

        df.to_csv(
            results_dir
            / "scaffold_rounds.csv",
            index=False
        )

    summary = {

        "algorithm": "SCAFFOLD",

        "num_agents": args.num_agents,

        "configured_rounds": args.rounds,

        "completed_rounds": len(
            strategy.history
        ),

        "local_steps": args.local_steps,

        "local_lr": args.local_lr,

        "global_lr": args.global_lr,

        "execution_time_seconds":
            elapsed,

        "upload_bytes":
            strategy.total_upload_bytes,

        "download_bytes":
            strategy.total_download_bytes
    }

    with open(

        results_dir
        / "scaffold_training_summary.json",

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(
            summary,
            f,
            indent=4
        )

    print("\n" + "=" * 65)
    print("RESUME FINAL DU SERVEUR")
    print("=" * 65)

    print("Algorithme : SCAFFOLD")

    print("Agents :", args.num_agents)

    print(
        "Rounds termines :",
        len(strategy.history)
    )

    print(
        "Temps total :",
        round(elapsed, 2),
        "secondes"
    )

    print(
        "Upload des tenseurs :",
        round(
            strategy.total_upload_bytes
            / 1024**2,
            4
        ),
        "Mio"
    )

    print(
        "Download des tenseurs :",
        round(
            strategy.total_download_bytes
            / 1024**2,
            4
        ),
        "Mio"
    )

    print(
        "Modele : "
        "models/scaffold_global_latest.pth"
    )

    if len(strategy.history) == args.rounds:

        print(
            "\n[OK] ENTRAINEMENT "
            "SCAFFOLD TERMINE"
        )

    else:

        print(
            "\n[ATTENTION] "
            "Entrainement incomplet."
        )


if __name__ == "__main__":

    main()
