
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch

from torch.utils.data import Dataset
import torch.nn.functional as F


class MultiAttributeDataset(Dataset):

    def __init__(
        self,
        data_dir,
        split="train",
        image_size=160
    ):

        self.data_dir = Path(data_dir) / "center_single"
        self.image_size = image_size

        self.images = []
        self.labels = []

        files = sorted(
            self.data_dir.glob(f"*_{split}.npz")
        )

        if not files:
            raise FileNotFoundError(
                f"Aucun fichier trouvé pour {split}"
            )

        for npz_path in files:

            xml_path = npz_path.with_suffix(".xml")

            # Charger les images du puzzle
            with np.load(npz_path) as data:
                images = data["image"]

            # Charger les attributs symboliques
            root = ET.parse(xml_path).getroot()
            panels = list(root.iter("Panel"))

            if len(images) != len(panels):
                raise ValueError(
                    f"Nombre d'images et panels différent : "
                    f"{npz_path.name}"
                )

            for i, panel in enumerate(panels):

                entities = list(panel.iter("Entity"))

                # center_single : un objet par image
                if len(entities) != 1:
                    raise ValueError(
                        f"{xml_path.name}, panel {i} : "
                        f"{len(entities)} entités"
                    )

                entity = entities[0]

                # PyTorch attend des indices à partir de 0
                labels = {
                    "type": int(entity.get("Type")) - 1,
                    "size": int(entity.get("Size")),
                    "color": int(entity.get("Color"))
                }

                self.images.append(images[i].copy())
                self.labels.append(labels)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image = torch.tensor(
            self.images[index],
            dtype=torch.float32
        )

        # Image : [1, H, W]
        image = image.unsqueeze(0) / 255.0

        if image.shape[-2:] != (
            self.image_size,
            self.image_size
        ):
            image = F.interpolate(
                image.unsqueeze(0),
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False
            ).squeeze(0)

        labels = {
            key: torch.tensor(value, dtype=torch.long)
            for key, value in self.labels[index].items()
        }

        return image, labels


if __name__ == "__main__":

    for split in ["train", "val", "test"]:

        dataset = MultiAttributeDataset(
            "data/type_300",
            split=split
        )

        image, labels = dataset[0]

        print(f"\nSplit : {split}")
        print("Nombre d'images :", len(dataset))
        print("Dimensions :", image.shape)
        print(
            "Labels :",
            {k: v.item() for k, v in labels.items()}
        )
