
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader

from utils.multi_attribute_dataset import MultiAttributeDataset
from models.multi_attribute_cnn import MultiAttributeCNN

import argparse

parser = argparse.ArgumentParser()
parser.add_argument(
    "--type-weight",
    type=int,
    choices=[1, 2],
    default=1
)
args = parser.parse_args()

# 1. Configuration
torch.manual_seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

epochs = 20
batch_size = 32
learning_rate = 0.001

patience = 4
min_delta = 0.0001

attributes = ["type", "size", "color"]

Path("outputs").mkdir(exist_ok=True)

checkpoint_path = (
    "outputs/multi_attribute_cnn_best.pt"
    if args.type_weight == 1
    else "outputs/multi_attribute_cnn_type2_best.pt"
)
print("Appareil utilisé :", device)


# 2. Charger les datasets
train_dataset = MultiAttributeDataset(
    "data/type_300",
    split="train",
    image_size=160
)

val_dataset = MultiAttributeDataset(
    "data/type_300",
    split="val",
    image_size=160
)

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False
)

print("Train :", len(train_dataset))
print("Validation :", len(val_dataset))


# 3. Modèle
model = MultiAttributeCNN().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=learning_rate
)


# 4. Fonction pour entraîner ou évaluer
def run_epoch(loader, training=False):

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_samples = 0

    correct = {attr: 0 for attr in attributes}
    exact_correct = 0

    for images, labels in loader:

        images = images.to(device)
        labels = {
            key: value.to(device)
            for key, value in labels.items()
        }

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            outputs = model(images)

            # Une loss par attribut
            losses = {
                attr: criterion(outputs[attr], labels[attr])
                for attr in attributes
            }

            # Loss totale multi-tâches
            # loss = sum(losses.values())
            loss=(args.type_weight*losses["type"] + losses["size"] + losses["color"])

            if training:
                loss.backward()
                optimizer.step()

        batch_size_current = images.size(0)

        total_loss += loss.item() * batch_size_current
        total_samples += batch_size_current

        # Exact Match : les 3 prédictions doivent être correctes
        exact_mask = torch.ones(
            batch_size_current,
            dtype=torch.bool,
            device=device
        )

        for attr in attributes:

            predictions = outputs[attr].argmax(dim=1)

            is_correct = predictions == labels[attr]

            correct[attr] += is_correct.sum().item()

            exact_mask &= is_correct

        exact_correct += exact_mask.sum().item()

    metrics = {
        "loss": total_loss / total_samples,
        "exact": 100 * exact_correct / total_samples
    }

    for attr in attributes:
        metrics[attr] = 100 * correct[attr] / total_samples

    return metrics


# 5. Early Stopping
best_val_loss = float("inf")
best_epoch = 0
best_metrics = None

epochs_without_improvement = 0


# 6. Entraînement
for epoch in range(epochs):

    train_metrics = run_epoch(
        train_loader,
        training=True
    )

    val_metrics = run_epoch(
        val_loader,
        training=False
    )

    print(f"\nEpoch {epoch + 1}/{epochs}")

    print(
        f"Train Loss: {train_metrics['loss']:.4f} | "
        f"Val Loss: {val_metrics['loss']:.4f}"
    )

    print(
        f"Val Type: {val_metrics['type']:.2f}% | "
        f"Size: {val_metrics['size']:.2f}% | "
        f"Color: {val_metrics['color']:.2f}%"
    )

    print(
        f"Val Exact Match: {val_metrics['exact']:.2f}%"
    )

    # Sauvegarder si la validation loss diminue
    if val_metrics["loss"] < best_val_loss - min_delta:

        best_val_loss = val_metrics["loss"]
        best_epoch = epoch + 1
        best_metrics = val_metrics.copy()

        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            checkpoint_path
        )

        print("Meilleur modèle sauvegardé.")

    else:

        epochs_without_improvement += 1

        print(
            "Sans amélioration :",
            f"{epochs_without_improvement}/{patience}"
        )

        if epochs_without_improvement >= patience:
            print("Early Stopping activé !")
            break


# 7. Résultats finaux
print("\nEntraînement terminé.")

print("Meilleure époque :", best_epoch)

print(
    f"Meilleure Validation Loss : {best_val_loss:.4f}"
)

print(
    f"Type Accuracy : {best_metrics['type']:.2f}%"
)

print(
    f"Size Accuracy : {best_metrics['size']:.2f}%"
)

print(
    f"Color Accuracy : {best_metrics['color']:.2f}%"
)

print(
    f"Exact Match Accuracy : {best_metrics['exact']:.2f}%"
)
