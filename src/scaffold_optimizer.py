
import torch
import torch.nn as nn


# =========================================================
# 1. INITIALISATION DES VARIABLES DE CONTROLE
# =========================================================

def initialize_control(model):

    return [
        torch.zeros_like(p.detach())
        for p in model.parameters()
    ]


# =========================================================
# 2. COPIE DES PARAMETRES DU MODELE
# =========================================================

def clone_parameters(model):

    return [
        p.detach().clone()
        for p in model.parameters()
    ]


# =========================================================
# 3. CHARGEMENT DES PARAMETRES GLOBAUX
# =========================================================

@torch.no_grad()
def set_parameters(model, parameters):

    model_parameters = list(model.parameters())

    if len(model_parameters) != len(parameters):
        raise ValueError(
            "Nombre de parametres incompatible."
        )

    for p, value in zip(
        model_parameters,
        parameters
    ):

        if p.shape != value.shape:
            raise ValueError(
                "Dimensions incompatibles."
            )

        p.copy_(
            value.to(
                device=p.device,
                dtype=p.dtype
            )
        )


# =========================================================
# 4. OPTIMISEUR SGD CORRIGE PAR SCAFFOLD
# =========================================================

class ScaffoldOptimizer(torch.optim.SGD):

    def __init__(self, params, lr=0.01):

        super().__init__(
            params,
            lr=lr,
            momentum=0,
            weight_decay=0
        )

    @torch.no_grad()
    def scaffold_step(
        self,
        global_control,
        local_control
    ):

        parameters = [
            p
            for group in self.param_groups
            for p in group["params"]
        ]

        if not (
            len(parameters)
            == len(global_control)
            == len(local_control)
        ):
            raise ValueError(
                "Variables de controle incompatibles."
            )

        for p, c, c_i in zip(
            parameters,
            global_control,
            local_control
        ):

            if p.grad is None:
                raise RuntimeError(
                    "Gradient manquant."
                )

            if not (
                p.shape == c.shape == c_i.shape
            ):
                raise ValueError(
                    "Dimensions des controles invalides."
                )

            # Equation SCAFFOLD :
            # g_corrige = g - c_i + c

            p.grad.add_(
                c.to(p.device)
                - c_i.to(p.device)
            )

        # Mise a jour SGD avec gradient corrige

        super().step()


# =========================================================
# 5. APPRENTISSAGE LOCAL SCAFFOLD
# =========================================================

def train_scaffold(
    model,
    train_loader,
    global_parameters,
    global_control,
    local_control,
    device,
    local_steps=250,
    learning_rate=0.01,
    class_weights=None
):

    if local_steps <= 0:
        raise ValueError(
            "local_steps doit etre positif."
        )

    if learning_rate <= 0:
        raise ValueError(
            "Learning rate invalide."
        )

    if len(train_loader) == 0:
        raise ValueError(
            "Dataset local vide."
        )

    model.to(device)

    # Initialiser le modele local a partir
    # du modele global recu du serveur.

    set_parameters(
        model,
        global_parameters
    )

    model.train()

    initial_parameters = clone_parameters(model)

    global_control = [
        c.detach().to(device)
        for c in global_control
    ]

    local_control = [
        c.detach().to(device)
        for c in local_control
    ]

    optimizer = ScaffoldOptimizer(
        model.parameters(),
        lr=learning_rate
    )

    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    data_iterator = iter(train_loader)

    # -----------------------------------------------------
    # Entrainement pendant K mises a jour locales
    # -----------------------------------------------------

    for step in range(local_steps):

        try:

            X, y = next(data_iterator)

        except StopIteration:

            data_iterator = iter(train_loader)
            X, y = next(data_iterator)

        X = X.to(
            device,
            non_blocking=True
        )

        y = y.to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(X)

        loss = criterion(logits, y)

        if not torch.isfinite(loss):
            raise RuntimeError(
                "Loss non finie."
            )

        loss.backward()

        # Correction des gradients SCAFFOLD

        optimizer.scaffold_step(
            global_control,
            local_control
        )

        batch_size = y.size(0)

        total_loss += (
            loss.item() * batch_size
        )

        predictions = logits.argmax(dim=1)

        total_correct += (
            predictions == y
        ).sum().item()

        total_samples += batch_size

    # -----------------------------------------------------
    # Parametres locaux apres entrainement
    # -----------------------------------------------------

    final_parameters = clone_parameters(model)

    # =====================================================
    # 6. MISE A JOUR DES VARIABLES DE CONTROLE
    # =====================================================

    new_local_control = []
    delta_weights = []
    delta_control = []

    with torch.no_grad():

        for w, w_i, c, c_i in zip(
            initial_parameters,
            final_parameters,
            global_control,
            local_control
        ):

            # SCAFFOLD - Option II
            # c_i_new = c_i - c + (w - w_i)/(K*lr)

            c_i_new = (
                c_i
                - c
                + (w - w_i)
                / (local_steps * learning_rate)
            )

            # Variation du modele local

            dw = w_i - w

            # Variation du controle local

            dc = c_i_new - c_i

            if not torch.isfinite(dw).all():
                raise RuntimeError(
                    "Variation du modele invalide."
                )

            if not torch.isfinite(dc).all():
                raise RuntimeError(
                    "Variation du controle invalide."
                )

            new_local_control.append(
                c_i_new.detach().cpu()
            )

            delta_weights.append(
                dw.detach().cpu()
            )

            delta_control.append(
                dc.detach().cpu()
            )

    # =====================================================
    # 7. STATISTIQUES LOCALES
    # =====================================================

    metrics = {

        "train_loss":
            total_loss / total_samples,

        "train_accuracy":
            total_correct / total_samples,

        "local_steps":
            local_steps,

        "processed_samples":
            total_samples
    }

    return {
        "delta_weights": delta_weights,
        "delta_control": delta_control,
        "new_local_control": new_local_control,
        "metrics": metrics
    }
