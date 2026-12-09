from pathlib import Path
import json
import numpy as np
import torch

from flwr.server.strategy import Strategy

from flwr.common import (
    FitIns,
    EvaluateIns,
    ndarrays_to_parameters,
    parameters_to_ndarrays
)

from model import IDSModel

from data_utils import get_input_dim
import data_utils_v2

from scaffold_optimizer import (
    clone_parameters,
    initialize_control,
    set_parameters
)


ROOT = Path(__file__).resolve().parents[1]


class ScaffoldStrategy(Strategy):

    # =====================================================
    # 1. INITIALISATION DU SERVEUR SCAFFOLD
    # =====================================================

    def __init__(
        self,
        num_agents=3,
        local_steps=250,
        local_lr=0.01,
        global_lr=1.0,
        data_version="v1",
        imbalance_mode="weighted_loss",
        run_id=None
    ):

        super().__init__()

        if num_agents < 2:
            raise ValueError(
                "Au moins deux agents sont necessaires."
            )

        if local_steps <= 0:
            raise ValueError("Local steps invalide.")

        if local_lr <= 0 or global_lr <= 0:
            raise ValueError("Learning rate invalide.")

        if data_version not in ("v1", "v2"):
            raise ValueError("Version invalide.")
        if imbalance_mode not in ("weighted_loss", "weighted_sampling"):
            raise ValueError("Mode invalide.")
        if data_version == "v2" and num_agents != 3:
            raise ValueError("V2 contient exactement trois agents.")
        self.data_version = data_version
        self.imbalance_mode = imbalance_mode if data_version == "v2" else "standard"
        self.input_dim = (data_utils_v2.get_input_dim() if data_version == "v2" else get_input_dim())
        if data_version == "v2" and self.input_dim != 67:
            raise ValueError("Dimension V2 inattendue.")
        self.num_agents = num_agents
        self.local_steps = local_steps
        self.local_lr = local_lr
        self.global_lr = global_lr

        self.models_dir = ROOT / "models"
        self.results_dir = ROOT / "results"
        if data_version == "v2":
            self.models_dir = self.models_dir / "v2" / imbalance_mode
            self.results_dir = self.results_dir / "v2" / imbalance_mode
        if run_id is not None:
            if not run_id or not all(c.isalnum() or c in "_-" for c in run_id):
                raise ValueError("Identifiant de run invalide.")
            self.models_dir = self.models_dir / run_id
            self.results_dir = self.results_dir / run_id
            if self.models_dir.exists() or self.results_dir.exists():
                raise FileExistsError("Run deja existant : choisir un autre --run-id.")

        self.models_dir.mkdir(
            parents=True, exist_ok=True
        )

        self.results_dir.mkdir(
            parents=True, exist_ok=True
        )

        torch.manual_seed(42)

        # Modele global sur CPU
        # Le GPU est reserve aux agents.

        self.model = IDSModel(
            input_dim=self.input_dim,
            num_classes=3
        )

        self.global_weights = [
            p.cpu().numpy().copy()
            for p in clone_parameters(self.model)
        ]

        self.global_control = [
            c.cpu().numpy().copy()
            for c in initialize_control(self.model)
        ]

        self.n_tensors = len(
            self.global_weights
        )

        self.history = []

        self.total_upload_bytes = 0
        self.total_download_bytes = 0

        self.selected_clients = []
        self.client_identities = {}

        print("\n" + "=" * 65)
        print("SERVEUR SCAFFOLD")
        print("=" * 65)

        print("Nombre d'agents :", self.num_agents)
        print("Local steps :", self.local_steps)
        print("Local LR :", self.local_lr)
        print("Global LR :", self.global_lr)
        print("Version :", self.data_version)
        print("Mode :", self.imbalance_mode)
        print("Caracteristiques :", self.input_dim)
        print("Tenseurs :", self.n_tensors)
        print("Controle global initialise a zero.")

    # =====================================================
    # 2. PARAMETRES GLOBAUX INITIAUX
    # =====================================================

    def initialize_parameters(self, client_manager):

        return ndarrays_to_parameters(
            self.global_weights
            + self.global_control
        )

    # =====================================================
    # 3. CONFIGURATION DE L'ENTRAINEMENT
    # =====================================================

    def configure_fit(
        self,
        server_round,
        parameters,
        client_manager
    ):

        print("\n" + "=" * 65)
        print(f"ROUND {server_round}")
        print("=" * 65)

        # Selection initiale des agents.
        # Les memes agents participent ensuite
        # a tous les rounds.

        if not self.selected_clients:

            self.selected_clients = (
                client_manager.sample(
                    num_clients=self.num_agents,
                    min_num_clients=self.num_agents
                )
            )

            if len(self.selected_clients) != self.num_agents:

                raise RuntimeError(
                    "Nombre d'agents connectes insuffisant."
                )

        available = client_manager.all()

        for client in self.selected_clients:

            if client.cid not in available:

                raise RuntimeError(
                    "Un agent selectionne est deconnecte."
                )

        config = {

            "data_version": self.data_version,
            "imbalance_mode": self.imbalance_mode,
            "server_round":
                int(server_round),

            "local_steps":
                int(self.local_steps),

            "learning_rate":
                float(self.local_lr)
        }

        fit_ins = FitIns(
            parameters,
            config
        )

        payload_bytes = sum(
            a.nbytes
            for a in (
                self.global_weights
                + self.global_control
            )
        )

        self.total_download_bytes += (
            payload_bytes * self.num_agents
        )

        print(
            "Agents selectionnes :",
            len(self.selected_clients)
        )

        print(
            "Distribution du modele global "
            "et du controle global."
        )

        return [
            (client, fit_ins)
            for client in self.selected_clients
        ]

    # =====================================================
    # 4. AGREGATION SCAFFOLD
    # =====================================================

    def aggregate_fit(
        self,
        server_round,
        results,
        failures
    ):

        # Participation complete obligatoire.

        if failures or len(results) != self.num_agents:

            raise RuntimeError(
                "Round incomplet. Arret pour "
                "preserver la coherence SCAFFOLD."
            )

        all_delta_weights = []
        all_delta_controls = []

        client_metrics = []

        observed_ids = set()

        for client_proxy, fit_res in results:

            arrays = parameters_to_ndarrays(
                fit_res.parameters
            )

            if len(arrays) != 2 * self.n_tensors:

                raise ValueError(
                    "Nombre de tenseurs recu invalide."
                )

            delta_weights = arrays[
                :self.n_tensors
            ]

            delta_controls = arrays[
                self.n_tensors:
            ]

            # Verification des dimensions

            for dw, dc, w, c in zip(
                delta_weights,
                delta_controls,
                self.global_weights,
                self.global_control
            ):

                if dw.shape != w.shape:

                    raise ValueError(
                        "Dimension Delta W invalide."
                    )

                if dc.shape != c.shape:

                    raise ValueError(
                        "Dimension Delta C invalide."
                    )

                if not np.isfinite(dw).all():

                    raise ValueError(
                        "Delta W non fini."
                    )

                if not np.isfinite(dc).all():

                    raise ValueError(
                        "Delta C non fini."
                    )

            metrics = dict(fit_res.metrics)
            if self.data_version == "v2":
                if metrics.get("data_version") != "v2" or metrics.get("imbalance_mode") != self.imbalance_mode:
                    raise RuntimeError("Version ou mode client incompatible.")
                expected_sizes = {1: 196833, 2: 129952, 3: 106387}
                if fit_res.num_examples != expected_sizes.get(int(metrics["agent_id"])):
                    raise RuntimeError("Effectif Train V2 incompatible.")

            agent_id = int(
                metrics["agent_id"]
            )

            if agent_id not in range(
                1, self.num_agents + 1
            ):

                raise ValueError(
                    "Identifiant agent inattendu."
                )

            if agent_id in observed_ids:

                raise ValueError(
                    "Agent duplique."
                )

            observed_ids.add(agent_id)

            if int(metrics["round"]) != server_round:

                raise ValueError(
                    "Round client invalide."
                )

            # Verifier que l'identite reste stable

            cid = client_proxy.cid

            if cid in self.client_identities:

                if self.client_identities[cid] != agent_id:

                    raise RuntimeError(
                        "Identite client modifiee."
                    )

            else:

                self.client_identities[cid] = agent_id

            all_delta_weights.append(
                delta_weights
            )

            all_delta_controls.append(
                delta_controls
            )

            client_metrics.append(metrics)

            self.total_upload_bytes += sum(
                a.nbytes for a in arrays
            )

        # -------------------------------------------------
        # Moyenne uniforme des variations Delta W
        # et des variations Delta C.
        # -------------------------------------------------

        mean_delta_weights = [

            np.mean(
                np.stack(values),
                axis=0,
                dtype=np.float64
            )

            for values in zip(
                *all_delta_weights
            )
        ]

        mean_delta_controls = [

            np.mean(
                np.stack(values),
                axis=0,
                dtype=np.float64
            )

            for values in zip(
                *all_delta_controls
            )
        ]

        # -------------------------------------------------
        # Equation SCAFFOLD du modele global :
        #
        # w_new = w + global_lr * mean(Delta W)
        # -------------------------------------------------

        self.global_weights = [

            (
                w + self.global_lr * dw
            ).astype(np.float32)

            for w, dw in zip(
                self.global_weights,
                mean_delta_weights
            )
        ]

        # -------------------------------------------------
        # Equation SCAFFOLD du controle global :
        #
        # c_new = c + mean(Delta C)
        # -------------------------------------------------

        self.global_control = [

            (c + dc).astype(np.float32)

            for c, dc in zip(
                self.global_control,
                mean_delta_controls
            )
        ]

        if not all(
            np.isfinite(a).all()
            for a in (
                self.global_weights
                + self.global_control
            )
        ):

            raise RuntimeError(
                "Parametres globaux non finis."
            )

        # Normes des mises a jour globales

        weight_update_norm = float(
            np.sqrt(
                sum(
                    np.sum(
                        (self.global_lr * a) ** 2
                    )
                    for a in mean_delta_weights
                )
            )
        )

        control_update_norm = float(
            np.sqrt(
                sum(
                    np.sum(a ** 2)
                    for a in mean_delta_controls
                )
            )
        )

        # Metriques moyennes des agents

        mean_loss = float(
            np.mean([
                m["train_loss"]
                for m in client_metrics
            ])
        )

        mean_accuracy = float(
            np.mean([
                m["train_accuracy"]
                for m in client_metrics
            ])
        )

        # Mesure de dispersion des mises a jour

        update_dispersion = float(
            np.sqrt(
                np.mean([
                    sum(
                        np.sum(
                            (
                                dw.astype(np.float64)
                                - mean_dw
                            ) ** 2
                        )
                        for dw, mean_dw in zip(
                            agent_updates,
                            mean_delta_weights
                        )
                    )
                    for agent_updates
                    in all_delta_weights
                ])
            )
        )

        round_record = {

            "round": int(server_round),

            "participating_agents":
                len(results),

            "train_loss":
                mean_loss,

            "train_accuracy":
                mean_accuracy,

            "global_weight_update_norm":
                weight_update_norm,

            "global_control_update_norm":
                control_update_norm,

            "update_dispersion":
                update_dispersion,

            "upload_bytes_total":
                self.total_upload_bytes,

            "download_bytes_total":
                self.total_download_bytes,

            "clients":
                client_metrics
        }

        self.history.append(round_record)

        self.save_checkpoint(server_round)

        self.save_history()

        print("\n[AGREGATION SCAFFOLD]")

        print(
            "Agents participants :",
            len(results)
        )

        print(
            "Train Loss moyenne :",
            round(mean_loss, 6)
        )

        print(
            "Train Accuracy moyenne :",
            round(mean_accuracy * 100, 2),
            "%"
        )

        print(
            "Norme mise a jour globale W :",
            weight_update_norm
        )

        print(
            "Norme mise a jour globale C :",
            control_update_norm
        )

        print(
            "Dispersion des mises a jour :",
            update_dispersion
        )

        print("[OK] Agregation SCAFFOLD terminee.")

        return (

            ndarrays_to_parameters(
                self.global_weights
                + self.global_control
            ),

            {
                "train_loss": mean_loss,
                "train_accuracy": mean_accuracy,
                "update_dispersion": update_dispersion
            }
        )

    # =====================================================
    # 5. CONFIGURATION DE LA VALIDATION
    # =====================================================

    def configure_evaluate(
        self,
        server_round,
        parameters,
        client_manager
    ):

        evaluate_ins = EvaluateIns(
            parameters,
            {"server_round": int(server_round), "data_version": self.data_version, "imbalance_mode": self.imbalance_mode}
        )

        payload_bytes = sum(
            a.nbytes
            for a in (
                self.global_weights
                + self.global_control
            )
        )

        self.total_download_bytes += (
            payload_bytes * len(self.selected_clients)
        )

        return [
            (client, evaluate_ins)
            for client in self.selected_clients
        ]

    # =====================================================
    # 6. AGREGATION DES METRIQUES DE VALIDATION
    # =====================================================

    def aggregate_evaluate(
        self,
        server_round,
        results,
        failures
    ):

        if failures or len(results) != self.num_agents:

            raise RuntimeError(
                "Validation distribuee incomplete."
            )

        total_samples = sum(
            res.num_examples
            for _, res in results
        )

        if total_samples <= 0:

            raise RuntimeError(
                "Aucune observation de validation."
            )

        validation_loss = sum(
            res.loss * res.num_examples
            for _, res in results
        ) / total_samples

        validation_accuracy = sum(
            res.metrics["accuracy"]
            * res.num_examples
            for _, res in results
        ) / total_samples

        # Moyenne des scores macro locaux.
        # Ce n'est pas le F1 macro calcule
        # sur toutes les predictions reunies.

        mean_f1 = float(
            np.mean([
                res.metrics["f1_macro"]
                for _, res in results
            ])
        )

        mean_precision = float(
            np.mean([
                res.metrics["precision_macro"]
                for _, res in results
            ])
        )

        mean_recall = float(
            np.mean([
                res.metrics["recall_macro"]
                for _, res in results
            ])
        )

        metrics = {

            "validation_loss":
                float(validation_loss),

            "validation_accuracy":
                float(validation_accuracy),

            "mean_client_f1_macro":
                mean_f1,

            "mean_client_precision_macro":
                mean_precision,

            "mean_client_recall_macro":
                mean_recall
        }

        if not self.history or self.history[-1]["round"] != server_round:
            raise RuntimeError("Round de validation inattendu.")

        if self.data_version == "v2":
            cm = np.zeros((3, 3), dtype=np.int64)
            seen = set()
            expected_support = {1: [17491, 2, 3135], 2: [17491, 2, 3135], 3: [17491, 2, 3134]}
            for proxy, res in results:
                m = res.metrics
                aid = int(m["agent_id"])
                if aid in seen or self.client_identities.get(proxy.cid) != aid:
                    raise RuntimeError("Identite de validation incompatible.")
                seen.add(aid)
                if m.get("data_version") != "v2" or m.get("imbalance_mode") != self.imbalance_mode:
                    raise RuntimeError("Mode de validation incompatible.")
                local_cm = np.array([[m[f"cm_{i}_{j}"] for j in range(3)] for i in range(3)])
                if not np.issubdtype(local_cm.dtype, np.integer) or (local_cm < 0).any():
                    raise ValueError("Matrice de confusion invalide.")
                if local_cm.sum() != res.num_examples or not np.array_equal(local_cm.sum(axis=1), expected_support[aid]):
                    raise ValueError("Effectifs de validation V2 incompatibles.")
                cm += local_cm
            if total_samples != 61883 or not np.array_equal(cm.sum(axis=1), [52473, 6, 9404]):
                raise RuntimeError("Distribution globale V2 incompatible.")
            tp = np.diag(cm).astype(np.float64)
            support = cm.sum(axis=1)
            predicted = cm.sum(axis=0)
            recall = np.divide(tp, support, out=np.zeros(3), where=support > 0)
            precision = np.divide(tp, predicted, out=np.zeros(3), where=predicted > 0)
            f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(3), where=(precision + recall) > 0)
            metrics.update({
                "validation_accuracy": float(tp.sum() / cm.sum()),
                "balanced_accuracy": float(recall.mean()),
                "macro_f1": float(f1.mean()),
                "macro_precision": float(precision.mean()),
                "recall_ftp": float(recall[1]),
                "precision_ftp": float(precision[1]),
                "f1_ftp": float(f1[1]),
                "ftp_detected": int(cm[1, 1]),
                "ftp_support": int(support[1]),
            })
            for i, name in enumerate(("benign", "ftp", "ssh")):
                metrics[f"recall_{name}"] = float(recall[i])
                metrics[f"precision_{name}"] = float(precision[i])
                metrics[f"f1_{name}"] = float(f1[i])
            self.history[-1]["confusion_matrix"] = cm.tolist()
            print("Matrice de confusion globale :\n", cm)
            print("Balanced Accuracy :", round(100 * recall.mean(), 4), "%")
            print("F1 Macro global :", round(f1.mean(), 6))
            print("FTP detectes :", int(cm[1, 1]), "/", int(support[1]))

        if not all(
            np.isfinite(v)
            for v in metrics.values()
        ):

            raise RuntimeError(
                "Metriques de validation invalides."
            )

        self.history[-1].update(metrics)

        self.history[-1]["validation_samples"] = (
            int(total_samples)
        )

        self.history[-1]["validation_clients"] = [

            {
                "num_examples": res.num_examples,
                "loss": float(res.loss),
                **dict(res.metrics)
            }

            for _, res in results
        ]

        self.history[-1]["download_bytes_total"] = (
            self.total_download_bytes
        )

        self.save_history()

        print("\n[VALIDATION DISTRIBUEE]")

        print("Round :", server_round)

        print(
            "Validation Loss :",
            round(validation_loss, 6)
        )

        print(
            "Validation Accuracy :",
            round(validation_accuracy * 100, 2),
            "%"
        )

        print(
            "F1 Macro moyen des agents :",
            round(mean_f1, 6)
        )

        print("[OK] Validation globale distribuee.")

        return float(validation_loss), metrics

    # =====================================================
    # 7. EVALUATION CENTRALISEE
    # =====================================================

    def evaluate(
        self,
        server_round,
        parameters
    ):

        # Le test global reste reserve
        # a l'evaluation finale.

        return None

    # =====================================================
    # 8. SAUVEGARDE DU MODELE GLOBAL
    # =====================================================

    def save_checkpoint(self, server_round):

        tensors = [
            torch.from_numpy(a.copy())
            for a in self.global_weights
        ]

        set_parameters(
            self.model,
            tensors
        )

        checkpoint = {

            "algorithm": "SCAFFOLD",
            "data_version": self.data_version,
            "imbalance_mode": self.imbalance_mode,

            "round": int(server_round),

            "num_agents": self.num_agents,

            "input_dim": self.input_dim,

            "num_classes": 3,

            "model_state_dict":
                self.model.state_dict(),

            "global_control": [
                torch.from_numpy(a.copy())
                for a in self.global_control
            ],

            "local_steps": self.local_steps,

            "local_lr": self.local_lr,

            "global_lr": self.global_lr
        }

        torch.save(
            checkpoint,
            self.models_dir
            / "scaffold_global_latest.pth"
        )

        print("[OK] Modele global sauvegarde.")

    # =====================================================
    # 9. SAUVEGARDE DE L'HISTORIQUE
    # =====================================================

    def save_history(self):

        report = {

            "algorithm": "SCAFFOLD",
            "data_version": self.data_version,
            "imbalance_mode": self.imbalance_mode,

            "num_agents": self.num_agents,

            "local_steps": self.local_steps,

            "local_lr": self.local_lr,

            "global_lr": self.global_lr,

            "total_upload_bytes":
                self.total_upload_bytes,

            "total_download_bytes":
                self.total_download_bytes,

            "rounds": self.history
        }

        with open(
            self.results_dir / "scaffold_history.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                report,
                f,
                indent=4
            )

    def __repr__(self):

        return (
            f"ScaffoldStrategy("
            f"num_agents={self.num_agents}, "
            f"local_steps={self.local_steps})"
        )
