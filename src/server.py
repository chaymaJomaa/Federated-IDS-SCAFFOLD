from pathlib import Path
import argparse
import time
import json

import flwr as fl
import pandas as pd

from scaffold_strategy import ScaffoldStrategy

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Serveur Flower SCAFFOLD")
    parser.add_argument("--num-agents", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-steps", type=int, default=250)
    parser.add_argument("--local-lr", type=float, default=0.01)
    parser.add_argument("--global-lr", type=float, default=1.0)
    parser.add_argument("--address", default="127.0.0.1:8080")
    parser.add_argument("--data-version", choices=["v1", "v2"], default="v1")
    parser.add_argument("--imbalance-mode", choices=["weighted_loss", "weighted_sampling"], default="weighted_loss")
    parser.add_argument("--run-id", default=None, help="Identifiant unique pour conserver les experiences")
    args = parser.parse_args()

    if args.rounds <= 0:
        parser.error("Nombre de rounds invalide.")
    if args.num_agents != 3 and args.data_version == "v2":
        parser.error("V2 contient exactement trois agents.")
    if args.data_version == "v2" and args.run_id is None:
        parser.error("Indiquer --run-id pour proteger les resultats V2.")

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
        global_lr=args.global_lr,
        data_version=args.data_version,
        imbalance_mode=args.imbalance_mode,
        run_id=args.run_id,
    )
    config = fl.server.ServerConfig(num_rounds=args.rounds, round_timeout=600.0)
    start = time.perf_counter()
    print("\nDemarrage du serveur Flower...")
    print(f"En attente de {args.num_agents} agents IDS.")
    try:
        fl.server.start_server(server_address=args.address, config=config, strategy=strategy)
    finally:
        elapsed = time.perf_counter() - start
        results_dir = strategy.results_dir
        if strategy.history:
            rows = [{k: v for k, v in record.items() if not isinstance(v, (list, dict))} for record in strategy.history]
            pd.DataFrame(rows).to_csv(results_dir / "scaffold_rounds.csv", index=False)
        completed = sum("validation_accuracy" in record for record in strategy.history)
        summary = {
            "algorithm": "SCAFFOLD",
            "data_version": strategy.data_version,
            "imbalance_mode": strategy.imbalance_mode,
            "run_id": args.run_id,
            "num_agents": args.num_agents,
            "input_dim": strategy.input_dim,
            "configured_rounds": args.rounds,
            "aggregated_rounds": len(strategy.history),
            "completed_rounds": completed,
            "local_steps": args.local_steps,
            "local_lr": args.local_lr,
            "global_lr": args.global_lr,
            "execution_time_seconds": elapsed,
            "upload_bytes": strategy.total_upload_bytes,
            "download_bytes": strategy.total_download_bytes,
            "global_test_used": False,
        }
        with open(results_dir / "scaffold_training_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=4)
        print("\n" + "=" * 65)
        print("RESUME FINAL DU SERVEUR")
        print("=" * 65)
        print("Algorithme : SCAFFOLD")
        print("Version :", strategy.data_version)
        print("Mode :", strategy.imbalance_mode)
        print("Rounds valides :", completed, "/", args.rounds)
        print("Temps total :", round(elapsed, 2), "secondes")
        print("Upload des tenseurs :", round(strategy.total_upload_bytes / 1024**2, 4), "Mio")
        print("Download des tenseurs :", round(strategy.total_download_bytes / 1024**2, 4), "Mio")
        print("Resultats :", results_dir)
        if strategy.history:
            print("Modele :", strategy.models_dir / "scaffold_global_latest.pth")
        if completed == args.rounds:
            print("[OK] ENTRAINEMENT SCAFFOLD TERMINE")
        else:
            print("[ATTENTION] Entrainement incomplet.")


if __name__ == "__main__":
    main()
