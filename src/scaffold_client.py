
from pathlib import Path
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import flwr as fl

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from model import (
    IDSModel,
    get_device
)

from data_utils import (
    load_partition,
    get_input_dim
)

from scaffold_optimizer import (
    initialize_control,
    clone_parameters,
    set_parameters,
    train_scaffold
)


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

BATCH_SIZE = 1024
LEARNING_RATE = 0.01
LOCAL_STEPS = 250

SEED = 42


# =========================================================
# 2. CONVERSION DES PARAMETRES
# =========================================================

def tensors_to_numpy(tensors):

    return [
        t.detach().cpu().numpy().copy()
        for t in tensors
    ]


def numpy_to_tensors(arrays):

    return [
        torch.from_numpy(
            np.array(array, copy=True)
        ).float()
        for array in arrays
    ]


# =========================================================
# 3. AGENT IDS SCAFFOLD
# =========================================================

class ScaffoldClient(fl.client.NumPyClient):

    def __init__(self, agent_id):

        if agent_id not in (1, 2, 3):
            raise ValueError(
                "Identifiant agent invalide."
            )

        self.agent_id = agent_id

        torch.manual_seed(SEED + agent_id)

        self.device = get_device()

        if self.device.type != "cuda":
            raise RuntimeError(
                "GPU CUDA non disponible."
            )

        torch.cuda.manual_seed_all(
            SEED + agent_id
        )

        # Modele neuronal local

        self.model = IDSModel(
            input_dim=get_input_dim(),
            num_classes=3
        ).to(self.device)

        # Controle local persistant c_i

        self.local_control = [
            c.cpu()
            for c in initialize_control(
                self.model
            )
        ]

        self.n_tensors = len(
            list(self.model.parameters())
        )

        # Chargement uniquement des donnees locales

        self.train_loader = load_partition(
            f"agent_{agent_id}_train",
            batch_size=BATCH_SIZE,
            shuffle=True
        )

        self.val_loader = load_partition(
            f"agent_{agent_id}_val",
            batch_size=BATCH_SIZE,
            shuffle=False
        )

        self.train_size = len(
            self.train_loader.dataset
        )

        self.val_size = len(
            self.val_loader.dataset
        )

        self.last_round = 0

        print("\n" + "=" * 60)
        print(f"AGENT IDS {self.agent_id}")
        print("=" * 60)

        print("Algorithme : SCAFFOLD")
        print("Device :", self.device)

        print(
            "GPU :",
            torch.cuda.get_device_name(0)
        )

        print("Train :", self.train_size)
        print("Validation :", self.val_size)
        print("Tenseurs :", self.n_tensors)
        print("Controle local initialise.")

    # =====================================================
    # 4. IDENTIFICATION DE L'AGENT
    # =====================================================

    def get_properties(self, config):

        return {
            "agent_id": int(self.agent_id),
            "algorithm": "SCAFFOLD",
            "train_samples": int(self.train_size),
            "validation_samples": int(self.val_size),
            "device": str(self.device)
        }

    # =====================================================
    # 5. PARAMETRES INITIAUX
    # =====================================================

    def get_parameters(self, config):

        weights = clone_parameters(
            self.model
        )

        controls = initialize_control(
            self.model
        )

        return tensors_to_numpy(
            weights + controls
        )

    # =====================================================
    # 6. ENTRAINEMENT LOCAL SCAFFOLD
    # =====================================================

    def fit(self, parameters, config):

        server_round = int(
            config["server_round"]
        )

        local_steps = int(
            config.get(
                "local_steps",
                LOCAL_STEPS
            )
        )

        learning_rate = float(
            config.get(
                "learning_rate",
                LEARNING_RATE
            )
        )

        if server_round != self.last_round + 1:

            raise RuntimeError(
                "Round inattendu. "
                "Verifier la synchronisation."
            )

        if len(parameters) != 2 * self.n_tensors:

            raise ValueError(
                "Nombre de tenseurs recus invalide."
            )

        print("\n" + "-" * 60)

        print(
            f"Agent {self.agent_id} "
            f"| Round {server_round}"
        )

        print("Local steps :", local_steps)
        print("Learning rate :", learning_rate)

        # Separation du modele global w
        # et du controle global c

        global_weights = numpy_to_tensors(
            parameters[:self.n_tensors]
        )

        global_control = numpy_to_tensors(
            parameters[self.n_tensors:]
        )

        start = time.perf_counter()

        # Appel du moteur SCAFFOLD deja valide

        result = train_scaffold(
            model=self.model,
            train_loader=self.train_loader,
            global_parameters=global_weights,
            global_control=global_control,
            local_control=self.local_control,
            device=self.device,
            local_steps=local_steps,
            learning_rate=learning_rate
        )

        # Conserver le nouveau controle local
        # pour le prochain round

        self.local_control = result[
            "new_local_control"
        ]

        self.last_round = server_round

        # Informations a transmettre au serveur

        delta_weights = result[
            "delta_weights"
        ]

        delta_control = result[
            "delta_control"
        ]

        updates = tensors_to_numpy(
            delta_weights + delta_control
        )

        torch.cuda.synchronize()

        elapsed = (
            time.perf_counter() - start
        )

        # Normes des mises a jour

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

        metrics = {

            "agent_id":
                int(self.agent_id),

            "round":
                int(server_round),

            "train_loss":
                float(result["metrics"]["train_loss"]),

            "train_accuracy":
                float(result["metrics"]["train_accuracy"]),

            "local_steps":
                int(local_steps),

            "processed_samples":
                int(result["metrics"]["processed_samples"]),

            "delta_weight_norm":
                float(weight_norm),

            "delta_control_norm":
                float(control_norm),

            "training_time":
                float(elapsed),

            "upload_bytes":
                int(sum(a.nbytes for a in updates))
        }

        print(
            "Train Loss :",
            round(metrics["train_loss"], 6)
        )

        print(
            "Train Accuracy :",
            round(metrics["train_accuracy"] * 100, 2),
            "%"
        )

        print("Norme Delta W :", weight_norm)
        print("Norme Delta C :", control_norm)
        print("Temps :", round(elapsed, 3), "s")

        print("[OK] Entrainement local termine.")

        return updates, self.train_size, metrics

    # =====================================================
    # 7. EVALUATION LOCALE
    # =====================================================

    def evaluate(self, parameters, config):

        if len(parameters) != 2 * self.n_tensors:

            raise ValueError(
                "Parametres globaux incompatibles."
            )

        global_weights = numpy_to_tensors(
            parameters[:self.n_tensors]
        )

        # Evaluation du modele global
        # sur la validation de cet agent

        set_parameters(
            self.model,
            global_weights
        )

        self.model.eval()

        criterion = nn.CrossEntropyLoss(
            reduction="sum"
        )

        total_loss = 0.0

        all_predictions = []
        all_labels = []

        with torch.no_grad():

            for X, y in self.val_loader:

                X = X.to(
                    self.device,
                    non_blocking=True
                )

                y = y.to(
                    self.device,
                    non_blocking=True
                )

                logits = self.model(X)

                loss = criterion(logits, y)

                total_loss += loss.item()

                predictions = logits.argmax(
                    dim=1
                )

                all_predictions.extend(
                    predictions.cpu().tolist()
                )

                all_labels.extend(
                    y.cpu().tolist()
                )

        average_loss = (
            total_loss / self.val_size
        )

        accuracy = accuracy_score(
            all_labels,
            all_predictions
        )

        precision = precision_score(
            all_labels,
            all_predictions,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            all_labels,
            all_predictions,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            all_labels,
            all_predictions,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0
        )

        metrics = {

            "agent_id":
                int(self.agent_id),

            "accuracy":
                float(accuracy),

            "precision_macro":
                float(precision),

            "recall_macro":
                float(recall),

            "f1_macro":
                float(f1)
        }

        print(
            f"\nAgent {self.agent_id} "
            "- Validation"
        )

        print("Loss :", round(average_loss, 6))
        print("Accuracy :", round(accuracy * 100, 2), "%")
        print("F1 Macro :", round(f1, 6))

        return (
            float(average_loss),
            self.val_size,
            metrics
        )


# =========================================================
# 8. DEMARRAGE D'UN AGENT FLOWER
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--agent-id",
        type=int,
        required=True,
        choices=[1, 2, 3]
    )

    parser.add_argument(
        "--server-address",
        type=str,
        default="127.0.0.1:8080"
    )

    args = parser.parse_args()

    client = ScaffoldClient(
        agent_id=args.agent_id
    )

    print(
        "\nConnexion au serveur :",
        args.server_address
    )

    fl.client.start_client(
        server_address=args.server_address,
        client=client.to_client(),
        insecure=True
    )
