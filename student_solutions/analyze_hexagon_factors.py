
from collections import defaultdict
from functools import lru_cache
import xml.etree.ElementTree as ET

import torch
from torch.utils.data import DataLoader

from utils.type_dataset import TypeDataset
from models.type_cnn import TypeCNN

dataset = TypeDataset("data/type_300", "val")
loader = DataLoader(dataset, batch_size=32, shuffle=False)

model = TypeCNN(num_classes=5)
model.load_state_dict(
    torch.load(
        "outputs/type_cnn_best.pt",
        map_location="cpu",
        weights_only=True
    )
)
model.eval()

stats_size = defaultdict(lambda: [0, 0])
stats_angle = defaultdict(lambda: [0, 0])


@lru_cache(maxsize=100)
def charger_panneaux(xml_path):
    root = ET.parse(xml_path).getroot()
    return root.findall("./Panels/Panel")


index_global = 0

with torch.no_grad():
    for images, labels in loader:
        predictions = model(images).argmax(dim=1)

        for vrai, predit in zip(labels.tolist(),
                               predictions.tolist()):

            if vrai == 3:  # Hexagone
                path, panel_idx, _ = dataset.samples[index_global]
                panneaux = charger_panneaux(
                    str(path.with_suffix(".xml"))
                )

                entity = panneaux[panel_idx].find(
                    "./Struct/Component/Layout/Entity"
                )

                size = int(entity.get("Size"))
                angle = int(entity.get("Angle"))
                erreur = int(vrai != predit)

                stats_size[size][0] += 1
                stats_size[size][1] += erreur

                stats_angle[angle][0] += 1
                stats_angle[angle][1] += erreur

            index_global += 1


def afficher_stats(titre, stats):
    print(f"\n{titre}")
    print("Valeur | Total | Erreurs | Taux d'erreur")

    for valeur, (total, erreurs) in sorted(stats.items()):
        taux = 100 * erreurs / total
        print(
            f"{valeur:>6} | {total:>5} | "
            f"{erreurs:>7} | {taux:>6.2f}%"
        )


afficher_stats("ERREURS SELON LA TAILLE", stats_size)
afficher_stats("ERREURS SELON L'ANGLE", stats_angle)
