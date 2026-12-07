
import torch
import torch.nn as nn


class MultiAttributeCNN(nn.Module):

    def __init__(self):
        super().__init__()

        # 1. Extraction de caractéristiques partagée
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((4, 4))
        )

        # 2. Représentation partagée
        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 64),
            nn.ReLU()
        )

        # 3. Trois têtes de classification
        self.type_head = nn.Linear(64, 5)
        self.size_head = nn.Linear(64, 6)
        self.color_head = nn.Linear(64, 10)

    def forward(self, x):

        features = self.features(x)
        shared_features = self.shared(features)

        return {
            "type": self.type_head(shared_features),
            "size": self.size_head(shared_features),
            "color": self.color_head(shared_features)
        }


if __name__ == "__main__":

    model = MultiAttributeCNN()

    # Deux images fictives
    x = torch.randn(2, 1, 160, 160)

    outputs = model(x)

    print("Entrée :", x.shape)

    for name, output in outputs.items():
        print(f"{name} :", output.shape)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print("Nombre de paramètres :", total_params)

    # Vérifier le calcul de la loss
    criterion = nn.CrossEntropyLoss()

    labels = {
        "type": torch.tensor([0, 3]),
        "size": torch.tensor([4, 2]),
        "color": torch.tensor([2, 7])
    }

    loss_type = criterion(outputs["type"], labels["type"])
    loss_size = criterion(outputs["size"], labels["size"])
    loss_color = criterion(outputs["color"], labels["color"])

    total_loss = loss_type + loss_size + loss_color

    # Vérifier que les gradients se calculent correctement
    total_loss.backward()

    print("Loss totale :", round(total_loss.item(), 4))
    print("Backward : OK")
