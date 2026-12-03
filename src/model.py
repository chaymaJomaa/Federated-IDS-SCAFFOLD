
import torch
import torch.nn as nn


class IDSModel(nn.Module):

    def __init__(
        self,
        input_dim=68,
        num_classes=3,
        dropout=0.2
    ):

        super().__init__()

        self.network = nn.Sequential(

            # Premiere couche cachee
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),

            # Deuxieme couche cachee
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(dropout),

            # Couche de sortie
            nn.Linear(64, num_classes)
        )

    def forward(self, x):

        return self.network(x)


def get_device():

    return torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )


def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
