
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader

from utils.mobilenet_type_dataset import MobileNetTypeDataset
from models.type_mobileNet import create_mobilenet


# 1. Configuration
torch.manual_seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

epochs = 20
batch_size = 16
learning_rate = 0.001

patience = 4
min_delta = 0.0001

Path("outputs").mkdir(exist_ok=True)

print("Appareil utilise :", device)


# 2. Chargement des données
train_dataset = MobileNetTypeDataset(
    "data/type_300", "train", image_size=160
)

val_dataset = MobileNetTypeDataset(
    "data/type_300", "val", image_size=160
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


# 3. Charger MobileNet pré-entraîné
model = create_mobilenet(num_classes=5).to(device)

# Geler tous les paramètres
for param in model.parameters():
    param.requires_grad = False

# Dégeler uniquement la dernière couche
for param in model.classifier[-1].parameters():
    param.requires_grad = True

trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Paramètres entraînables :", trainable_params)


# 4. Loss et optimiseur
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.classifier[-1].parameters(),
    lr=learning_rate
)


# 5. Variables Early Stopping
best_val_loss = float("inf")
best_val_acc = 0.0
best_epoch = 0
epochs_without_improvement = 0


# 6. Entraînement
for epoch in range(epochs):

    # Le backbone gelé conserve ses statistiques BatchNorm.
    # Les gradients restent actifs pour la dernière couche.
    model.eval()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)
        train_correct += (predictions == labels).sum().item()
        train_total += labels.size(0)

    train_loss /= train_total
    train_acc = 100 * train_correct / train_total


    # 7. Validation
    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)
            val_correct += (predictions == labels).sum().item()
            val_total += labels.size(0)

    val_loss /= val_total
    val_acc = 100 * val_correct / val_total

    print(
        f"Epoch {epoch+1}/{epochs} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_acc:.2f}% | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.2f}%"
    )


    # 8. Early Stopping
    if val_loss < best_val_loss - min_delta:

        best_val_loss = val_loss
        best_val_acc = val_acc
        best_epoch = epoch + 1
        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            "outputs/type_mobilenet_frozen_best.pt"
        )

        print("Meilleur modèle sauvegardé.")

    else:
        epochs_without_improvement += 1

        print(
            f"Pas d'amélioration : "
            f"{epochs_without_improvement}/{patience}"
        )

        if epochs_without_improvement >= patience:
            print("Early Stopping activé !")
            break


print("\nEntraînement terminé.")
print("Meilleure époque :", best_epoch)
print(f"Meilleure Validation Loss : {best_val_loss:.4f}")
print(f"Validation Accuracy correspondante : {best_val_acc:.2f}%")
