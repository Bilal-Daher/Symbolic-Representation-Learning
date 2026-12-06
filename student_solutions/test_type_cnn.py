
import torch
from torch.utils.data import DataLoader

from utils.type_dataset import TypeDataset, FORMES
from models.type_cnn import TypeCNN
# from models.type_cnn_8x8 import TypeCNN

# Configuration
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Charger les données de test
test_dataset = TypeDataset("data/type_300", "test", image_size=160)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

# Charger le meilleur CNN entraîné
model = TypeCNN(num_classes=5).to(device)

model.load_state_dict(
    torch.load(
        "outputs/type_cnn_best_160.pt",
        map_location=device,
        weights_only=True
    )
)

model.eval()

total = 0
correct = 0

correct_by_class = [0] * 5
total_by_class = [0] * 5

# Évaluation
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

print("\nPrécision par forme :")

for i, forme in enumerate(FORMES):
    acc = 100 * correct_by_class[i] / total_by_class[i]
    print(f"{forme}: {acc:.2f}%")

print(f"Pixels des images est: {test_dataset[0][0].shape}")