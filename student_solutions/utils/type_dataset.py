from pathlib import Path
from collections import Counter
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


FORMES = ["triangle", "carre", "pentagone", "hexagone", "cercle"]


class TypeDataset(Dataset):

    def __init__(self, data_dir, split, image_size=64):

        self.image_size = image_size
        self.samples = []

        dossier = Path(data_dir) / "center_single"
        fichiers = sorted(dossier.glob(f"RAVEN_*_{split}.npz"))

        if not fichiers:
            raise FileNotFoundError(f"Aucun fichier pour {split}")

        for npz_path in fichiers:

            xml_path = npz_path.with_suffix(".xml")
            root = ET.parse(xml_path).getroot()
            panneaux = root.findall("./Panels/Panel")

            if len(panneaux) != 16:
                raise ValueError(f"Nombre de panneaux incorrect : {xml_path}")

            for indice, panneau in enumerate(panneaux):

                objet = panneau.find(
                    "./Struct/Component/Layout/Entity"
                )

                if objet is None:
                    raise ValueError(f"Objet absent : {xml_path}")

                type_xml = int(objet.get("Type"))

                if not 1 <= type_xml <= 5:
                    raise ValueError(f"Type inattendu : {type_xml}")

                # PyTorch utilise des classes de 0 à 4
                etiquette = type_xml - 1

                self.samples.append(
                    (npz_path, indice, etiquette)
                )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        npz_path, indice, etiquette = self.samples[index]

        with np.load(npz_path) as data:
            image = data["image"][indice]

        # Redimensionnement pour accélérer l'entraînement CPU
        image = cv2.resize(
            image,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_AREA
        )

        # Conversion en tenseur PyTorch : (1, 64, 64)
        x = torch.from_numpy(image.copy()).float()
        x = x.unsqueeze(0) / 255.0

        y = torch.tensor(etiquette, dtype=torch.long)

        return x, y


if __name__ == "__main__":

    dossier = "data/type_300"

    for split in ["train", "val", "test"]:

        dataset = TypeDataset(dossier, split)
        x, y = dataset[0]

        print(f"\n{split.upper()}")
        print("Nombre d'images :", len(dataset))
        print("Dimension image :", x.shape)
        print("Premiere etiquette :", y.item(), FORMES[y.item()])

        distribution = Counter(
            etiquette for _, _, etiquette in dataset.samples
        )
        print("Distribution :", dict(sorted(distribution.items())))

        loader = DataLoader(
            dataset,
            batch_size=8,
            shuffle=(split == "train")
        )

        images, labels = next(iter(loader))

        print("Batch images :", images.shape)
        print("Batch labels :", labels.shape)