
import torch
import torch.nn as nn


class TypeCNN(nn.Module):

    def __init__(self, num_classes=5):
        super().__init__()

        # Extraction des caractéristiques visuelles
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

        # Classification de la forme
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":

    model = TypeCNN()

    # Batch fictif de 8 images
    x = torch.randn(8, 1, 64, 64)

    sortie = model(x)

    print("Entrée :", x.shape)
    print("Sortie :", sortie.shape)

    print(
        "Nombre de paramètres :",
        sum(p.numel() for p in model.parameters())
    )
