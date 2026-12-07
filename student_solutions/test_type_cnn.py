
import argparse
import torch

from torch.utils.data import DataLoader
from utils.type_dataset import TypeDataset, FORMES
from models.type_cnn import TypeCNN as TypeCNN4x4
from models.type_cnn_8x8 import TypeCNN as TypeCNN8x8


# Arguments
parser = argparse.ArgumentParser()

parser.add_argument(
    "--model",
    choices=["4x4", "8x8"],
    required=True
)

parser.add_argument(
    "--checkpoint",
    type=str,
    required=True
)

parser.add_argument(
    "--data-dir",
    type=str,
    default="data/type_300"
)

args = parser.parse_args()


# Configuration
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Modèle :", args.model)
print("Données :", args.data_dir)
print("Checkpoint :", args.checkpoint)


# Charger les données
test_dataset = TypeDataset(
    args.data_dir,
    "test",
    image_size=160
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)


# Choisir l'architecture
if args.model == "4x4":
    model = TypeCNN4x4(num_classes=5)
else:
    model = TypeCNN8x8(num_classes=5)

model = model.to(device)


# Charger les poids déjà entraînés
model.load_state_dict(
    torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=True
    )
)

model.eval()


# Évaluation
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


# Résultats
accuracy = 100 * correct / total

print(f"\nTest Accuracy : {accuracy:.2f}%")
print(f"Images correctes : {correct}/{total}")

print("\nRésultats par forme :")

for i, forme in enumerate(FORMES):

    if total_by_class[i] > 0:
        acc = 100 * correct_by_class[i] / total_by_class[i]
        print(
            f"{forme}: {acc:.2f}% "
            f"({correct_by_class[i]}/{total_by_class[i]})"
        )

print("\nDimensions des images :", test_dataset[0][0].shape)
