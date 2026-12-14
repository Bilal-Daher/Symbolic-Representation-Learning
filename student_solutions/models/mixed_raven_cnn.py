"""CNN multi-configuration a CINQ convolutions et NEUF slots."""
import torch
import torch.nn as nn


class MixedRavenCNN(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        # 5 convolutions : 1 -> 16 -> 32 -> 64 -> 96 -> 128
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(96, 128, 3, padding=1), nn.ReLU(),
        )
        # [B,128,10,10] -> [B,128,6,6] ; 9 regions de 2x2
        self.spatial_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.shared = nn.Sequential(
            nn.Linear(128 * 2 * 2, 128), nn.ReLU(), nn.Dropout(dropout)
        )
        self.presence_head = nn.Linear(128, 2)
        self.type_head = nn.Linear(128, 5)
        self.size_head = nn.Linear(128, 6)
        self.color_head = nn.Linear(128, 10)

    def forward(self, images):
        """Logits (sans Softmax) pour une CrossEntropyLoss correcte."""
        x = self.spatial_pool(self.features(images))
        batch, channels, height, width = x.shape
        assert (channels, height, width) == (128, 6, 6)
        x = x.reshape(batch, 128, 3, 2, 3, 2)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        x = x.reshape(batch, 9, 128 * 2 * 2)
        x = self.shared(x)
        return {
            "presence": self.presence_head(x),
            "type": self.type_head(x),
            "size": self.size_head(x),
            "color": self.color_head(x),
        }

    @torch.no_grad()
    def predict_proba(self, images):
        """Probabilites apres l'entrainement, via Softmax sur chaque tete."""
        self.eval()
        return {key: torch.softmax(logits, dim=-1)
                for key, logits in self(images).items()}