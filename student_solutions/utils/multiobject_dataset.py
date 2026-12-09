
from pathlib import Path
import ast
import xml.etree.ElementTree as ET

import numpy as np
import torch
from torch.utils.data import Dataset


class MultiObjectDataset(Dataset):

    # Positions des quatre emplacements
    SLOT_MAP = {
        (0.25, 0.25): 0,
        (0.75, 0.25): 2,
        (0.25, 0.75): 1,
        (0.75, 0.75): 3,
    }

    def __init__(
        self,
        data_dir="data/distribute_four_pilot",
        split="train"
    ):
        self.samples = []

        folder = Path(data_dir) / "distribute_four"

        files = sorted(
            folder.glob(f"*_{split}.npz")
        )

        if not files:
            raise FileNotFoundError(
                f"Aucun puzzle trouvé dans {folder}"
            )

        for npz_path in files:

            xml_path = npz_path.with_suffix(".xml")

            root = ET.parse(xml_path).getroot()
            panels = list(root.iter("Panel"))

            if len(panels) != 16:
                raise ValueError(
                    f"{xml_path}: {len(panels)} panels"
                )

            for panel_index, panel in enumerate(panels):

                presence = [0] * 4

                # -100 signifie que l'emplacement est vide
                types = [-100] * 4
                sizes = [-100] * 4
                colors = [-100] * 4

                for entity in panel.iter("Entity"):

                    bbox = ast.literal_eval(
                        entity.get("bbox")
                    )

                    position = (
                        round(float(bbox[0]), 2),
                        round(float(bbox[1]), 2)
                    )

                    if position not in self.SLOT_MAP:
                        raise ValueError(
                            f"Position inconnue : {position}"
                        )

                    slot = self.SLOT_MAP[position]

                    if presence[slot] == 1:
                        raise ValueError(
                            f"Deux objets dans le slot {slot}"
                        )

                    presence[slot] = 1

                    # Type XML : 1..5 -> indices 0..4
                    types[slot] = (
                        int(entity.get("Type")) - 1
                    )

                    # Size et Color : déjà indexés à 0
                    sizes[slot] = int(
                        entity.get("Size")
                    )

                    colors[slot] = int(
                        entity.get("Color")
                    )

                self.samples.append({
                    "path": npz_path,
                    "panel_index": panel_index,
                    "presence": presence,
                    "type": types,
                    "size": sizes,
                    "color": colors
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        sample = self.samples[index]

        with np.load(sample["path"]) as data:
            image = data["image"][
                sample["panel_index"]
            ].copy()

        image = (
            torch.from_numpy(image)
            .float()
            .unsqueeze(0)
            / 255.0
        )

        return {
            "image": image,
            "presence": torch.tensor(
                sample["presence"],
                dtype=torch.float32
            ),
            "type": torch.tensor(
                sample["type"],
                dtype=torch.long
            ),
            "size": torch.tensor(
                sample["size"],
                dtype=torch.long
            ),
            "color": torch.tensor(
                sample["color"],
                dtype=torch.long
            )
        }
