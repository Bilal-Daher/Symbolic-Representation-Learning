
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch

from models.multi_attribute_cnn_8x8 import MultiAttributeCNN8x8

import argparse

parser = argparse.ArgumentParser()

parser.add_argument(
    "--data-dir",
    default="data/type_300"
)

parser.add_argument(
    "--split",
    choices=["train", "val", "test"],
    default="val"
)

args = parser.parse_args()

# Configuration
device = torch.device("cpu")

folder = Path(args.data_dir) / "center_single"

model = MultiAttributeCNN8x8()

model.load_state_dict(
    torch.load(
        "outputs/multi_attribute_cnn_8x8_type2_best.pt",
        map_location=device,
        weights_only=True
    )
)

model.eval()

attributes = ["Type", "Size", "Color"]

errors = 0
correct_in_top2 = 0


# Parcourir les puzzles de validation
for npz_path in sorted(
    folder.glob(f"*_{args.split}.npz")
):

    xml_path = npz_path.with_suffix(".xml")

    with np.load(npz_path) as data:
        images = data["image"].copy()

    tensor = (
        torch.from_numpy(images)
        .float()
        .unsqueeze(1) / 255.0
    )

    with torch.no_grad():
        outputs = model(tensor)

    root = ET.parse(xml_path).getroot()
    panels = list(root.iter("Panel"))

    for i, panel in enumerate(panels):

        entity = next(panel.iter("Entity"))

        for attr in attributes:

            key = attr.lower()

            # Valeur XML
            true_label = int(entity.get(attr))

            # Type commence à 1 dans les XML
            true_index = (
                true_label - 1
                if attr == "Type"
                else true_label
            )

            # Probabilités du CNN
            probs = torch.softmax(
                outputs[key][i],
                dim=0
            )

            predicted = int(probs.argmax())

            if predicted == true_index:
                continue

            errors += 1

            top_probs, top_indices = torch.topk(
                probs, k=2
            )

            is_top2 = (
                true_index in top_indices.tolist()
            )

            correct_in_top2 += int(is_top2)

            print("\n-------------------------")
            print("Puzzle :", npz_path.name)
            print("Image :", i)
            print("Attribut :", attr)

            print("Vraie classe :", true_label)

            predicted_label = (
                predicted + 1
                if attr == "Type"
                else predicted
            )

            print("Classe prédite :", predicted_label)

            print(
                "Probabilité vraie classe :",
                f"{probs[true_index].item():.4f}"
            )

            print("Top 2 :")

            for index, probability in zip(
                top_indices.tolist(),
                top_probs.tolist()
            ):
                label = (
                    index + 1
                    if attr == "Type"
                    else index
                )

                print(
                    f"  Classe {label} : "
                    f"{probability:.4f}"
                )

            print(
                "Vraie classe dans Top 2 :",
                is_top2
            )


print("\n=== BILAN ===")
print("Erreurs d'attribut :", errors)

print(
    "Vraie classe présente dans Top 2 :",
    correct_in_top2
)

if errors:
    print(
        "Taux de récupération potentiel :",
        f"{100 * correct_in_top2/errors:.2f}%"
    )
