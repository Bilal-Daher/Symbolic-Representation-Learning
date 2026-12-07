
from pathlib import Path
import numpy as np
import torch
import xml.etree.ElementTree as ET

from models.multi_attribute_cnn_8x8 import MultiAttributeCNN8x8


# Configuration
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

folder = Path("data/type_300/center_single")
npz_path = sorted(folder.glob("*_val.npz"))[0]
xml_path = npz_path.with_suffix(".xml")

print("Puzzle :", npz_path.name)


# Charger le CNN entraîné
model = MultiAttributeCNN8x8().to(device)

model.load_state_dict(
    torch.load(
        "outputs/multi_attribute_cnn_8x8_type2_best.pt",
        map_location=device,
        weights_only=True
    )
)

model.eval()


# Charger les 16 images
with np.load(npz_path) as data:
    images = data["image"].copy()

assert images.shape == (16, 160, 160)

images_tensor = (
    torch.from_numpy(images)
    .float()
    .unsqueeze(1) / 255.0
).to(device)


# Prédictions CNN
with torch.no_grad():
    outputs = model(images_tensor)

predictions = []

for i in range(16):
    predictions.append({
        "Type": outputs["type"][i].argmax().item() + 1,
        "Size": outputs["size"][i].argmax().item(),
        "Color": outputs["color"][i].argmax().item()
    })


# XML utilisés seulement pour vérifier les prédictions
root = ET.parse(xml_path).getroot()
panels = list(root.iter("Panel"))

exact_correct = 0

print("\n=== COMPARAISON CNN / XML ===")

for i, panel in enumerate(panels):

    entity = next(panel.iter("Entity"))

    actual = {
        "Type": int(entity.get("Type")),
        "Size": int(entity.get("Size")),
        "Color": int(entity.get("Color"))
    }

    predicted = predictions[i]
    correct = predicted == actual

    exact_correct += int(correct)

    name = f"Case {i}" if i < 8 else f"Candidat {i-8}"

    print(f"\n{name}")
    print("CNN :", predicted)
    print("XML :", actual)
    print("Correct :", correct)

print(
    f"\nExact Match : {exact_correct}/16 "
    f"({100 * exact_correct / 16:.2f}%)"
)
