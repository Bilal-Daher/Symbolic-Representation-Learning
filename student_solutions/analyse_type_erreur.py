
import torch
import numpy as np
from torch.utils.data import DataLoader

from utils.type_dataset import TypeDataset, FORMES
from models.type_cnn import TypeCNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Charger la validation
dataset = TypeDataset("data/type_300", "val")
loader = DataLoader(dataset, batch_size=32, shuffle=False)

# Charger le CNN entraîné
model = TypeCNN(num_classes=5).to(device)
model.load_state_dict(
    torch.load(
        "outputs/type_cnn_best.pt",
        map_location=device,
        weights_only=True
    )
)
model.eval()

# Matrice : lignes = vraies classes, colonnes = prédictions
confusion = np.zeros((5, 5), dtype=int)

with torch.no_grad():
    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        predictions = outputs.argmax(dim=1).cpu().numpy()

        for vrai, predit in zip(labels.numpy(), predictions):
            confusion[vrai, predit] += 1

print("\nMATRICE DE CONFUSION")
print("Lignes = vraies classes")
print("Colonnes = classes prédites\n")

print("           ", " ".join(f"{i:>7}" for i in range(5)))
for i, ligne in enumerate(confusion):
    print(f"{FORMES[i]:<11}", " ".join(f"{n:>7}" for n in ligne))

print("\nERREURS SUR LES HEXAGONES")
for i in range(5):
    if i != 3 and confusion[3, i] > 0:
        print(
            f"Hexagone prédit comme {FORMES[i]} : "
            f"{confusion[3, i]} images"
        )
