"""Dataset I-RAVEN unifie : center_single, distribute_four, distribute_nine.

Chaque image possede neuf emplacements logiques (grille 3 x 3).
Les XML ne servent qu'aux etiquettes / diagnostics, jamais au raisonnement
neuro-symbolique final.
"""
from __future__ import annotations

import ast
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch
from torch.utils.data import Dataset

CONFIGS = ("center_single", "distribute_four", "distribute_nine")

# Le XML du generateur stocke bbox=(ligne, colonne, largeur, hauteur).
# Les slots sont TOUJOURS en ordre ligne-major sur une grille 3x3.
SLOT_MAPS = {
    "center_single": {(0.50, 0.50): 4},
    "distribute_four": {
        (0.25, 0.25): 0, (0.25, 0.75): 2,
        (0.75, 0.25): 6, (0.75, 0.75): 8,
    },
    "distribute_nine": {
        (0.16, 0.16): 0, (0.16, 0.50): 1, (0.16, 0.83): 2,
        (0.50, 0.16): 3, (0.50, 0.50): 4, (0.50, 0.83): 5,
        (0.83, 0.16): 6, (0.83, 0.50): 7, (0.83, 0.83): 8,
    },
}


def xml_panel_to_labels(panel, configuration):
    """Retourne quatre vecteurs de taille 9 pour un panel XML."""
    labels = {
        "presence": np.zeros(9, dtype=np.int64),
        "type": np.full(9, -100, dtype=np.int64),
        "size": np.full(9, -100, dtype=np.int64),
        "color": np.full(9, -100, dtype=np.int64),
    }
    mapping = SLOT_MAPS[configuration]
    for entity in panel.iter("Entity"):
        bbox = ast.literal_eval(entity.get("bbox"))
        coord = tuple(round(float(x), 2) for x in bbox[:2])
        if coord not in mapping:
            raise ValueError(f"{configuration} : position XML inconnue {coord}; verifier SLOT_MAPS")
        slot = mapping[coord]
        if labels["presence"][slot]:
            raise ValueError(f"{configuration} : deux objets dans le slot {slot}")
        typ = int(entity.get("Type")) - 1
        size = int(entity.get("Size"))
        color = int(entity.get("Color"))
        if not (0 <= typ < 5 and 0 <= size < 6 and 0 <= color < 10):
            raise ValueError(f"Attribut hors plage Type={typ}, Size={size}, Color={color}")
        labels["presence"][slot] = 1
        labels["type"][slot] = typ
        labels["size"][slot] = size
        labels["color"][slot] = color
    return labels


class MixedRavenDataset(Dataset):
    def __init__(self, data_dir, split, configurations=CONFIGS, max_puzzles_per_config=None):
        self.data_dir = Path(data_dir)
        self.split = split
        self.configurations = tuple(configurations)
        self.puzzles = []
        self.panel_labels = []

        for config in self.configurations:
            if config not in SLOT_MAPS:
                raise ValueError(f"Configuration non prise en charge : {config}")
            paths = sorted((self.data_dir / config).glob(f"*_{split}.npz"))
            if max_puzzles_per_config is not None:
                paths = paths[:max_puzzles_per_config]
            if not paths:
                raise FileNotFoundError(f"Aucun .npz '{split}' dans {self.data_dir / config}")
            for path in paths:
                xml_path = path.with_suffix(".xml")
                panels = list(ET.parse(xml_path).getroot().iter("Panel"))
                if len(panels) != 16:
                    raise ValueError(f"{xml_path} : {len(panels)} panels au lieu de 16")
                labels = [xml_panel_to_labels(panel, config) for panel in panels]
                self.puzzles.append((path, config))
                self.panel_labels.append(labels)

        # Cache limite aux 8 derniers puzzles; evite de stocker les 48 000 images en RAM.
        @lru_cache(maxsize=8)
        def load_puzzle(puzzle_index):
            with np.load(self.puzzles[puzzle_index][0], allow_pickle=False) as data:
                images = data["image"].copy()
            if images.shape != (16, 160, 160):
                raise ValueError(f"Dimensions inattendues : {images.shape}")
            return images
        self._load_puzzle = load_puzzle

    def __len__(self):
        return len(self.puzzles) * 16

    def __getitem__(self, index):
        puzzle_index, panel_index = divmod(int(index), 16)
        image = self._load_puzzle(puzzle_index)[panel_index]
        labels = self.panel_labels[puzzle_index][panel_index]
        config = self.puzzles[puzzle_index][1]
        result = {
            "image": torch.from_numpy(image.copy()).float().unsqueeze(0) / 255.0,
            "config_id": torch.tensor(CONFIGS.index(config), dtype=torch.long),
        }
        result.update({k: torch.from_numpy(v.copy()).long() for k, v in labels.items()})
        return result