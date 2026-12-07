
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v3_small
import argparse

from utils.mobilenet_type_dataset import MobileNetTypeDataset
from utils.type_dataset import FORMES

parser = argparse.ArgumentParser()

parser.add_argument(
    "--data-dir",
    type=str,
    default="data/type_300"
)

args = parser.parse_args()

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Charger les images de test
# test_dataset = MobileNetTypeDataset(
#     "data/type_300",
#     "test",
#     image_size=160
# )

test_dataset = MobileNetTypeDataset(
    args.data_dir,
    "test",
    image_size=160
)

test_loader = DataLoader(
    test_dataset,
    batch_size=16,
    shuffle=False
)

# Reconstruire MobileNet sans télécharger les poids ImageNet
# Nous chargerons directement nos poids entraînés
model = mobilenet_v3_small(weights=None)

in_features = model.classifier[-1].in_features
model.classifier[-1] = nn.Linear(in_features, 5)

model.load_state_dict(
    torch.load(
        "outputs/type_mobilenet_frozen_best.pt",
        map_location=device,
        weights_only=True
    )
)

model = model.to(device)
model.eval()

total = 0
correct = 0

correct_by_class = [0] * 5
total_by_class = [0] * 5

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        total += labels.size(0)
        correct += (predictions == labels).sum().item()

        for classe in range(5):

            mask = labels == classe

            total_by_class[classe] += mask.sum().item()

            correct_by_class[classe] += (
                (predictions == labels) & mask
            ).sum().item()


print(f"\nTest Accuracy : {100 * correct / total:.2f}%")
print(f"Images correctes : {correct}/{total}")

print("\nRésultats par forme :")

for i, forme in enumerate(FORMES):

    acc = 100 * correct_by_class[i] / total_by_class[i]

    print(
        f"{forme}: {acc:.2f}% "
        f"({correct_by_class[i]}/{total_by_class[i]})"
    )

print("\nDimensions des images :", test_dataset[0][0].shape)
