
import torch.nn as nn


class MultiObjectCNN(nn.Module):

    def __init__(self):
        super().__init__()

        # Extraction des caracteristiques visuelles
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

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )

        # Conserver une representation spatiale
        self.spatial_pool = nn.AdaptiveAvgPool2d((4, 4))

        # Representation partagee pour les 4 emplacements
        self.shared = nn.Sequential(
            nn.Linear(64 * 2 * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        # Tetes de classification
        self.presence_head = nn.Linear(128, 2)
        self.type_head = nn.Linear(128, 5)
        self.size_head = nn.Linear(128, 6)
        self.color_head = nn.Linear(128, 10)

    def forward(self, x):

        # x : [B, 1, 160, 160]
        x = self.features(x)

        # x : [B, 64, 4, 4]
        x = self.spatial_pool(x)

        batch_size = x.shape[0]

        # Diviser la grille en 4 regions de 2x2
        x = x.reshape(batch_size, 64, 2, 2, 2, 2)

        # Organiser les regions :
        # haut gauche, haut droit, bas gauche, bas droit
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()

        # [B, 4, 256]
        x = x.reshape(batch_size, 4, 256)

        # [B, 4, 128]
        x = self.shared(x)

        return {
            "presence": self.presence_head(x),
            "type": self.type_head(x),
            "size": self.size_head(x),
            "color": self.color_head(x)
        }
