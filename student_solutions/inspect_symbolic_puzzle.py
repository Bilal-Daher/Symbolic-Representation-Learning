
import numpy as np
import xml.etree.ElementTree as ET

from pathlib import Path


# Un puzzle du jeu de données
folder = Path("data/type_300/center_single")

npz_path = folder / "RAVEN_0_train.npz"
xml_path = npz_path.with_suffix(".xml")


# 1. Charger la bonne réponse
with np.load(npz_path) as data:
    target = int(data["target"].item())
    images = data["image"]

print("Nombre d'images :", len(images))
print("Réponse correcte :", target)


# 2. Lire les annotations XML
root = ET.parse(xml_path).getroot()

print("\n=== RÈGLES DU PUZZLE ===")

for rule in root.iter("Rule"):
    print(rule.attrib)


# 3. Lire les attributs de chaque panneau
panels = list(root.iter("Panel"))

print("\n=== CONTEXTE (8 cases) ===")

for i, panel in enumerate(panels):

    if i == 8:
        print("\n=== CANDIDATS (8 réponses) ===")

    entity = next(panel.iter("Entity"), None)

    if entity is None:
        continue

    attributes = {
        "Type": entity.get("Type"),
        "Size": entity.get("Size"),
        "Color": entity.get("Color")
    }

    if i < 8:
        print(f"Case {i} : {attributes}")
    else:
        candidate_index = i - 8

        marker = (
            " <-- CORRECT"
            if candidate_index == target
            else ""
        )

        print(
            f"Candidat {candidate_index} : "
            f"{attributes}{marker}"
        )
