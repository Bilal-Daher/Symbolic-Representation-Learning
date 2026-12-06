
import torch
import numpy as np
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET

from torch.utils.data import DataLoader
from utils.type_dataset import TypeDataset
from models.type_cnn import TypeCNN

device = torch.device("cpu")

dataset = TypeDataset("data/type_300", "val")
loader = DataLoader(dataset, batch_size=32, shuffle=False)

model = TypeCNN(num_classes=5)
model.load_state_dict(
    torch.load(
        "outputs/type_cnn_best.pt",
        map_location=device,
        weights_only=True
    )
)
model.eval()

erreurs = []
index_global = 0

with torch.no_grad():
    for images, labels in loader:
        predictions = model(images).argmax(dim=1)

        for vrai, predit in zip(labels, predictions):
            # Hexagone = 3, pentagone = 2
            if vrai.item() == 3 and predit.item() == 2:
                erreurs.append(index_global)

            index_global += 1

print("Hexagones confondus :", len(erreurs))

# Afficher les 12 premières erreurs
fig, axes = plt.subplots(3, 4, figsize=(12, 10))

for ax, idx in zip(axes.flat, erreurs[:12]):

    npz_path, panel_idx, label = dataset.samples[idx]

    with np.load(npz_path) as data:
        image = data["image"][panel_idx]

    xml_path = npz_path.with_suffix(".xml")
    root = ET.parse(xml_path).getroot()
    panels = root.findall("./Panels/Panel")

    entity = panels[panel_idx].find(
        "./Struct/Component/Layout/Entity"
    )

    size = entity.get("Size")
    angle = entity.get("Angle")

    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.set_title(
        f"Vrai : Hexagone\n"
        f"Prediction : Pentagone\n"
        f"Size={size}, Angle={angle}",
        fontsize=10
    )
    ax.axis("off")

for ax in list(axes.flat)[len(erreurs[:12]):]:
    ax.axis("off")

plt.suptitle("Analyse des erreurs du CNN", fontsize=15)
plt.tight_layout()

plt.savefig(
    "outputs/hexagon_errors_val.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
