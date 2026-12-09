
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
    f1_score,
    confusion_matrix
)

import data_utils
import data_utils_v2

from model import (
    IDSModel,
    get_device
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

BATCH_SIZE = 1024
LEARNING_RATE = 0.01
LOCAL_STEPS = 250

SEED = 42

CLASS_NAMES = [
    "Benign",
    "FTP-BruteForce",
    "SSH-Bruteforce"
]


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

    def __init__(
        self,
        agent_id,
        data_version="v1",
        imbalance_mode="weighted_loss"
    ):

        if data_version not in ("v1", "v2"):

            raise ValueError(
                "Version du dataset invalide."
            )

        if agent_id not in (1, 2, 3):

            raise ValueError(
                "Identifiant agent invalide."
            )

        self.data_version = data_version

        self.agent_id = agent_id

        # -------------------------------------------------
        # Selection de la version du dataset
        # -------------------------------------------------

        if imbalance_mode not in (
            "weighted_loss",
            "weighted_sampling"
        ):
            raise ValueError(
                "Mode de correction invalide."
            )

        self.imbalance_mode = imbalance_mode

        if self.data_version == "v2":

            self.data_module = data_utils_v2

            if self.imbalance_mode == "weighted_loss":

                self.class_weights = (
                    data_utils_v2.get_class_weights("cpu")
                )

            else:

                self.class_weights = None

        else:

            self.data_module = data_utils

            self.class_weights = None

        # -------------------------------------------------
        # Initialisation aleatoire
        # -------------------------------------------------

        torch.manual_seed(
            SEED + agent_id
        )

        self.device = get_device()

        if self.device.type != "cuda":

            raise RuntimeError(
                "GPU CUDA non disponible."
            )

        torch.cuda.manual_seed_all(
            SEED + agent_id
        )

        # -------------------------------------------------
        # Modele neuronal local
        # -------------------------------------------------

        self.input_dim = (
            self.data_module.get_input_dim()
        )

        self.model = IDSModel(

            input_dim=self.input_dim,

            num_classes=3

        ).to(self.device)

        # -------------------------------------------------
        # Controle local persistant SCAFFOLD
        # -------------------------------------------------

        self.local_control = [

            c.cpu()

            for c in initialize_control(
                self.model
            )

        ]

        self.n_tensors = len(
            list(self.model.parameters())
        )

        # -------------------------------------------------
        # Chargement des donnees locales
        # -------------------------------------------------

        if self.data_version == "v2":
            self.train_loader = self.data_module.load_partition(
                f"agent_{agent_id}_train",
                batch_size=BATCH_SIZE,
                shuffle=True,
                balanced=(self.imbalance_mode == "weighted_sampling"),
                seed=SEED + agent_id
            )
        else:
            self.train_loader = self.data_module.load_partition(
                f"agent_{agent_id}_train",
                batch_size=BATCH_SIZE,
                shuffle=True
            )

        expected_sampling = (
            self.data_version == "v2"
            and self.imbalance_mode == "weighted_sampling"
        )
        actual_sampling = isinstance(
            self.train_loader.sampler,
            torch.utils.data.WeightedRandomSampler
        )
        if actual_sampling != expected_sampling:
            raise RuntimeError("Sampler Train incompatible avec le mode choisi.")

        self.val_loader = (
            self.data_module.load_partition(

                f"agent_{agent_id}_val",

                batch_size=BATCH_SIZE,

                shuffle=False

            )
        )

        self.train_size = len(
            self.train_loader.dataset
        )

        self.val_size = len(
            self.val_loader.dataset
        )

        self.last_round = 0

        # -------------------------------------------------
        # Informations de l'agent
        # -------------------------------------------------

        print("\n" + "=" * 65)

        print(
            f"AGENT IDS {self.agent_id}"
        )

        print("=" * 65)

        print("Algorithme : SCAFFOLD")

        print(
            "Version dataset :",
            self.data_version.upper()
        )

        print("Device :", self.device)

        print(
            "GPU :",
            torch.cuda.get_device_name(0)
        )

        print(
            "Caracteristiques :",
            self.input_dim
        )

        print("Train :", self.train_size)

        print(
            "Validation :",
            self.val_size
        )

        print("Tenseurs :", self.n_tensors)
        print("Mode de correction :", self.imbalance_mode if self.data_version == "v2" else "standard")
        print("Type de sampler :", type(self.train_loader.sampler).__name__)

        print(
            "Loss ponderee :",
            "Oui"
            if self.class_weights is not None
            else "Non"
        )

        print(
            "Controle local initialise."
        )


    # =====================================================
    # 4. IDENTIFICATION DE L'AGENT
    # =====================================================

    def get_properties(self, config):

        return {

            "agent_id":
                int(self.agent_id),

            "algorithm":
                "SCAFFOLD",

            "data_version":
                self.data_version,

            "imbalance_mode":
                self.imbalance_mode if self.data_version == "v2" else "standard",

            "input_dim":
                int(self.input_dim),

            "train_samples":
                int(self.train_size),

            "validation_samples":
                int(self.val_size),

            "device":
                str(self.device)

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

        # -------------------------------------------------
        # Verification de la version
        # -------------------------------------------------

        expected_version = config.get(

            "data_version",

            self.data_version

        )

        if expected_version != self.data_version:

            raise RuntimeError(
                "Version serveur/client incompatible."
            )

        # -------------------------------------------------
        # Verification de la synchronisation
        # -------------------------------------------------

        if server_round != self.last_round + 1:

            raise RuntimeError(
                "Round inattendu. "
                "Verifier la synchronisation."
            )

        if len(parameters) != 2 * self.n_tensors:

            raise ValueError(
                "Nombre de tenseurs recus invalide."
            )

        print("\n" + "-" * 65)

        print(

            f"Agent {self.agent_id}"

            f" | Version {self.data_version.upper()}"

            f" | Round {server_round}"

        )

        print("Local steps :", local_steps)

        print(
            "Learning rate :",
            learning_rate
        )

        # -------------------------------------------------
        # Separation du modele global w
        # et du controle global c
        # -------------------------------------------------

        global_weights = numpy_to_tensors(

            parameters[:self.n_tensors]

        )

        global_control = numpy_to_tensors(

            parameters[self.n_tensors:]

        )

        # Verification des dimensions

        for p, w, c in zip(

            self.model.parameters(),

            global_weights,

            global_control

        ):

            if not (
                p.shape == w.shape == c.shape
            ):

                raise ValueError(
                    "Dimensions des tenseurs incompatibles."
                )

            if not torch.isfinite(w).all():

                raise ValueError(
                    "Parametres globaux non finis."
                )

            if not torch.isfinite(c).all():

                raise ValueError(
                    "Controle global non fini."
                )

        start = time.perf_counter()

        # -------------------------------------------------
        # Entrainement local SCAFFOLD
        # -------------------------------------------------

        result = train_scaffold(

            model=self.model,

            train_loader=self.train_loader,

            global_parameters=global_weights,

            global_control=global_control,

            local_control=self.local_control,

            device=self.device,

            local_steps=local_steps,

            learning_rate=learning_rate,

            class_weights=self.class_weights

        )

        # -------------------------------------------------
        # Conservation du controle local
        # -------------------------------------------------

        self.local_control = result[
            "new_local_control"
        ]

        self.last_round = server_round

        # -------------------------------------------------
        # Variations locales SCAFFOLD
        # -------------------------------------------------

        delta_weights = result[
            "delta_weights"
        ]

        delta_control = result[
            "delta_control"
        ]

        updates = tensors_to_numpy(

            delta_weights + delta_control

        )

        if not all(

            np.isfinite(a).all()

            for a in updates

        ):

            raise RuntimeError(
                "Mises a jour locales non finies."
            )

        torch.cuda.synchronize()

        elapsed = (
            time.perf_counter() - start
        )

        # -------------------------------------------------
        # Calcul des normes
        # -------------------------------------------------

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

        # -------------------------------------------------
        # Metriques locales
        # -------------------------------------------------

        metrics = {

            "agent_id":
                int(self.agent_id),

            "data_version":
                self.data_version,

            "imbalance_mode":
                self.imbalance_mode if self.data_version == "v2" else "standard",

            "round":
                int(server_round),

            "train_loss":
                float(
                    result["metrics"]["train_loss"]
                ),

            "train_accuracy":
                float(
                    result["metrics"]["train_accuracy"]
                ),

            "local_steps":
                int(local_steps),

            "processed_samples":
                int(
                    result["metrics"][
                        "processed_samples"
                    ]
                ),

            "delta_weight_norm":
                float(weight_norm),

            "delta_control_norm":
                float(control_norm),

            "training_time":
                float(elapsed),

            "upload_bytes":
                int(
                    sum(
                        a.nbytes
                        for a in updates
                    )
                )

        }

        print(

            "Train Loss :",

            round(
                metrics["train_loss"],
                6
            )

        )

        print(

            "Train Accuracy :",

            round(
                metrics["train_accuracy"] * 100,
                2
            ),

            "%"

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
            "Temps :",
            round(elapsed, 3),
            "s"
        )

        print(
            "[OK] Entrainement local termine."
        )

        return (

            updates,

            self.train_size,

            metrics

        )


    # =====================================================
    # 7. EVALUATION LOCALE
    # =====================================================

    def evaluate(self, parameters, config):

        expected_version = config.get(

            "data_version",

            self.data_version

        )

        if expected_version != self.data_version:

            raise RuntimeError(
                "Version de validation incompatible."
            )

        if len(parameters) != 2 * self.n_tensors:

            raise ValueError(
                "Parametres globaux incompatibles."
            )

        global_weights = numpy_to_tensors(

            parameters[:self.n_tensors]

        )

        # -------------------------------------------------
        # Chargement du modele global
        # -------------------------------------------------

        set_parameters(

            self.model,

            global_weights

        )

        self.model.eval()

        # Loss non ponderee en validation

        criterion = nn.CrossEntropyLoss(

            reduction="sum"

        )

        total_loss = 0.0

        all_predictions = []

        all_labels = []

        # -------------------------------------------------
        # Evaluation des donnees locales
        # -------------------------------------------------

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

                loss = criterion(
                    logits,
                    y
                )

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

        if not np.isfinite(average_loss):

            raise RuntimeError(
                "Loss de validation non finie."
            )

        # -------------------------------------------------
        # Calcul des metriques classiques
        # -------------------------------------------------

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

            "data_version":
                self.data_version,

            "imbalance_mode":
                self.imbalance_mode if self.data_version == "v2" else "standard",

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

            f"\nAgent {self.agent_id}"

            f" - Validation {self.data_version.upper()}"

        )

        print(

            "Loss :",

            round(average_loss, 6)

        )

        print(

            "Accuracy :",

            round(accuracy * 100, 4),

            "%"

        )

        print(

            "Precision Macro :",

            round(precision, 6)

        )

        print(

            "Recall Macro :",

            round(recall, 6)

        )

        print(

            "F1 Macro :",

            round(f1, 6)

        )

        # =================================================
        # 8. METRIQUES SUPPLEMENTAIRES POUR V2
        # =================================================

        if self.data_version == "v2":

            cm = confusion_matrix(

                all_labels,

                all_predictions,

                labels=[0, 1, 2]

            )

            assert cm.shape == (3, 3)

            assert cm.sum() == self.val_size

            # Transmission de la matrice de confusion
            # sous forme de valeurs scalaires Flower.

            for i in range(3):

                for j in range(3):

                    metrics[f"cm_{i}_{j}"] = int(

                        cm[i, j]

                    )

            print(
                "\nMatrice de confusion locale :"
            )

            print(cm)

            # ---------------------------------------------
            # Precision, Recall et F1 par classe
            # ---------------------------------------------

            class_recalls = []

            print("\nMetriques par classe :")

            for i, name in enumerate(CLASS_NAMES):

                tp = int(cm[i, i])

                support = int(
                    cm[i, :].sum()
                )

                predicted = int(
                    cm[:, i].sum()
                )

                class_recall = (

                    tp / support

                    if support > 0

                    else 0.0

                )

                class_precision = (

                    tp / predicted

                    if predicted > 0

                    else 0.0

                )

                class_f1 = (

                    2
                    * class_precision
                    * class_recall

                    / (
                        class_precision
                        + class_recall
                    )

                    if (
                        class_precision
                        + class_recall
                    ) > 0

                    else 0.0

                )

                metrics[
                    f"recall_class_{i}"
                ] = float(class_recall)

                metrics[
                    f"precision_class_{i}"
                ] = float(class_precision)

                metrics[
                    f"f1_class_{i}"
                ] = float(class_f1)

                metrics[
                    f"support_class_{i}"
                ] = int(support)

                class_recalls.append(
                    class_recall
                )

                print(

                    name,

                    "| Precision :",

                    round(
                        class_precision * 100,
                        4
                    ),

                    "% | Recall :",

                    round(
                        class_recall * 100,
                        4
                    ),

                    "% | F1 :",

                    round(class_f1, 6),

                    "| Support :",

                    support

                )

            # ---------------------------------------------
            # Balanced Accuracy
            # ---------------------------------------------

            balanced_accuracy = float(

                np.mean(class_recalls)

            )

            metrics[
                "balanced_accuracy"
            ] = balanced_accuracy

            print(

                "\nBalanced Accuracy :",

                round(
                    balanced_accuracy * 100,
                    4
                ),

                "%"

            )

            print(

                "Recall FTP-BruteForce :",

                round(
                    metrics["recall_class_1"]
                    * 100,
                    4
                ),

                "%"

            )

        return (

            float(average_loss),

            self.val_size,

            metrics

        )


# =========================================================
# 9. DEMARRAGE D'UN AGENT FLOWER
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(

        description="Agent IDS SCAFFOLD V1/V2"

    )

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

    parser.add_argument(

        "--data-version",

        type=str,

        choices=["v1", "v2"],

        default="v1"

    )

    parser.add_argument(
        "--imbalance-mode",
        choices=["weighted_loss", "weighted_sampling"],
        default="weighted_loss"
    )

    args = parser.parse_args()

    client = ScaffoldClient(

        agent_id=args.agent_id,

        data_version=args.data_version,
        imbalance_mode=args.imbalance_mode

    )

    print(

        "\nConnexion au serveur :",

        args.server_address

    )

    print(

        "Version utilisee :",

        args.data_version.upper()

    )

    fl.client.start_client(

        server_address=args.server_address,

        client=client.to_client(),

        insecure=True

    )
