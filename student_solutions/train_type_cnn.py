import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader

from utils.type_dataset import TypeDataset
from models.type_cnn import TypeCNN


# 1. Configuration
torch.manual_seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

epochs = 20
batch_size = 32
learning_rate = 0.001

print("Appareil utilise :", device)


# 2. Chargement des donnees
train_dataset = TypeDataset("data/type_300", "train", image_size=160)
val_dataset = TypeDataset("data/type_300", "val", image_size=160)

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


# 3. Initialisation du CNN
model = TypeCNN(num_classes=5).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=learning_rate
)


# 4. Entrainement
best_val_acc = 0.0
best_val_loss = float("inf")
best_epoch = 0

patience = 4
min_delta = 0.001
epochs_without_improvement = 0

Path("outputs").mkdir(exist_ok=True)

for epoch in range(epochs):

    model.train()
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

    # 5. Validation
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
    # Early Stopping et sauvegarde du meilleur modèle
    if val_loss < best_val_loss - min_delta:

        best_val_loss = val_loss
        best_val_acc = val_acc
        best_epoch = epoch + 1
        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            "outputs/type_cnn_best_160.pt"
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

print("\nEntrainement terminé.")
print(f"Meilleure époque : {best_epoch}")
print(f"Meilleure Validation Loss : {best_val_loss:.4f}")
print(f"Validation Accuracy correspondante : {best_val_acc:.2f}%")

print("\nEntrainement termine.")
print(f"Meilleure precision validation : {best_val_acc:.2f}%")


# Train cnn 8x8


# import torch
# import torch.nn as nn
# from pathlib import Path
# from torch.utils.data import DataLoader

# from utils.type_dataset import TypeDataset
# # from models.type_cnn import TypeCNN
# from models.type_cnn_8x8 import TypeCNN


# # 1. Configuration
# torch.manual_seed(42)

# device = torch.device(
#     "cuda" if torch.cuda.is_available() else "cpu"
# )

# epochs = 20
# batch_size = 32
# learning_rate = 0.001

# print("Appareil utilise :", device)


# # 2. Chargement des donnees
# train_dataset = TypeDataset("data/type_300", "train", image_size=160)
# val_dataset = TypeDataset("data/type_300", "val", image_size=160)

# train_loader = DataLoader(
#     train_dataset,
#     batch_size=batch_size,
#     shuffle=True
# )

# val_loader = DataLoader(
#     val_dataset,
#     batch_size=batch_size,
#     shuffle=False
# )


# # 3. Initialisation du CNN
# model = TypeCNN(num_classes=5).to(device)

# criterion = nn.CrossEntropyLoss()
# optimizer = torch.optim.Adam(
#     model.parameters(),
#     lr=learning_rate
# )


# # 4. Entrainement
# best_val_acc = 0.0
# Path("outputs").mkdir(exist_ok=True)
# best_val_loss = float("inf")

# patience = 4
# min_delta = 0.0001
# epochs_without_improvement = 0

# for epoch in range(epochs):

#     model.train()
#     train_loss = 0.0
#     train_correct = 0
#     train_total = 0

#     for images, labels in train_loader:

#         images = images.to(device)
#         labels = labels.to(device)

#         optimizer.zero_grad()

#         outputs = model(images)
#         loss = criterion(outputs, labels)

#         loss.backward()
#         optimizer.step()

#         train_loss += loss.item() * labels.size(0)
#         predictions = outputs.argmax(dim=1)

#         train_correct += (predictions == labels).sum().item()
#         train_total += labels.size(0)

#     train_loss /= train_total
#     train_acc = 100 * train_correct / train_total

#     # 5. Validation
#     model.eval()
#     val_loss = 0.0
#     val_correct = 0
#     val_total = 0

#     with torch.no_grad():

#         for images, labels in val_loader:

#             images = images.to(device)
#             labels = labels.to(device)

#             outputs = model(images)
#             loss = criterion(outputs, labels)

#             val_loss += loss.item() * labels.size(0)
#             predictions = outputs.argmax(dim=1)

#             val_correct += (predictions == labels).sum().item()
#             val_total += labels.size(0)

#     val_loss /= val_total
#     val_acc = 100 * val_correct / val_total

#     print(
#         f"Epoch {epoch+1}/{epochs} | "
#         f"Train Loss: {train_loss:.4f} | "
#         f"Train Acc: {train_acc:.2f}% | "
#         f"Val Loss: {val_loss:.4f} | "
#         f"Val Acc: {val_acc:.2f}%"
#     )

#     # Sauvegarder le meilleur modele
#     # Early Stopping
#     if val_loss < best_val_loss - min_delta:

#         best_val_loss = val_loss
#         best_val_acc = val_acc
#         epochs_without_improvement = 0

#         torch.save(
#             model.state_dict(),
#             "outputs/type_cnn_8x8_best.pt"
#         )

#         print("Meilleur modèle sauvegardé.")

#     else:
#         epochs_without_improvement += 1

#         print(
#             f"Pas d'amélioration : "
#             f"{epochs_without_improvement}/{patience}"
#         )

#         if epochs_without_improvement >= patience:
#             print("Early Stopping activé !")
#             break

# print("\nEntrainement termine.")
# print(f"Meilleure precision validation : {best_val_acc:.2f}%")