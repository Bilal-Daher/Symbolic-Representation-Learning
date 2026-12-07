
import torch
from torch.utils.data import DataLoader

from utils.multi_attribute_dataset import MultiAttributeDataset
from utils.type_dataset import FORMES
from models.multi_attribute_cnn import MultiAttributeCNN


import argparse

parser = argparse.ArgumentParser()

parser.add_argument(
    "--checkpoint",
    default="outputs/multi_attribute_cnn_best.pt"
)

args = parser.parse_args()

device = torch.device("cpu")

# Jeu de validation uniquement
dataset = MultiAttributeDataset(
    "data/type_300",
    split="val",
    image_size=160
)

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=False
)

# Charger le meilleur modèle enregistré
model = MultiAttributeCNN().to(device)

model.load_state_dict(
    torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=True
    )
)

model.eval()

# Matrice 5 x 5
confusion = torch.zeros(
    (5, 5),
    dtype=torch.int64
)

with torch.no_grad():

    for images, labels in loader:

        outputs = model(images)
        predictions = outputs["type"].argmax(dim=1)

        for true, pred in zip(
            labels["type"],
            predictions
        ):
            confusion[true.item(), pred.item()] += 1


print("\nMatrice de confusion - Type")
print("Lignes = vraies classes")
print("Colonnes = classes prédites\n")

print("Classes :", FORMES)
print(confusion.numpy())

print("\nPrécision par forme :")

for i, forme in enumerate(FORMES):

    total = confusion[i].sum().item()
    correct = confusion[i, i].item()

    accuracy = 100 * correct / total

    print(
        f"{forme}: {accuracy:.2f}% "
        f"({correct}/{total})"
    )

print("\nConfusions les plus fréquentes :")

errors = []

for i in range(5):
    for j in range(5):
        if i != j and confusion[i, j] > 0:
            errors.append(
                (confusion[i, j].item(), FORMES[i], FORMES[j])
            )

for count, true, predicted in sorted(
    errors, reverse=True
):
    print(
        f"{true} prédit comme {predicted} : "
        f"{count} images"
    )
