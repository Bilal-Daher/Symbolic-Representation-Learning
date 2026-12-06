
import torch
import torch.nn as nn

from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights
)


def create_mobilenet(num_classes=5):

    # Charger les poids pré-entraînés sur ImageNet
    weights = MobileNet_V3_Small_Weights.DEFAULT
    model = mobilenet_v3_small(weights=weights)

    # Remplacer la classification à 1000 classes par 5
    in_features = model.classifier[-1].in_features

    model.classifier[-1] = nn.Linear(
        in_features,
        num_classes
    )

    return model


if __name__ == "__main__":

    model = create_mobilenet()
    model.eval()

    # Deux images fictives avec trois canaux
    x = torch.randn(2, 3, 160, 160)

    with torch.no_grad():
        output = model(x)

    print("Entrée :", x.shape)
    print("Sortie :", output.shape)

    print(
        "Nombre de paramètres :",
        sum(p.numel() for p in model.parameters())
    )
