"""Verification rapide des 3 grilles, des labels et des dimensions CNN."""
# Les scripts de ce dossier sont voisins de models/ et utils/.
# Ajouter student_solutions/ aux chemins d'import pour les executer directement.
import sys
from pathlib import Path

STUDENT_SOLUTIONS = Path(__file__).resolve().parents[1]
if str(STUDENT_SOLUTIONS) not in sys.path:
    sys.path.insert(0, str(STUDENT_SOLUTIONS))


import argparse
import torch
from models.mixed_raven_cnn import MixedRavenCNN
from utils.mixed_raven_dataset import MixedRavenDataset, CONFIGS, SLOT_MAPS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/iraven_3x1000")
    args = p.parse_args()

    expected = {
        "center_single": {4},
        "distribute_four": {0, 2, 6, 8},
        "distribute_nine": set(range(9)),
    }
    for config in CONFIGS:
        slots = set(SLOT_MAPS[config].values())
        assert slots == expected[config], (config, slots)
        print(f"{config}: slots autorises {sorted(slots)}")

    for split in ("train", "val", "test"):
        ds = MixedRavenDataset(args.data_dir, split, max_puzzles_per_config=2)
        print(f"{split}: 2 puzzles/config -> {len(ds)} images controlees")
        for i in range(len(ds)):
            item = ds[i]
            assert item["image"].shape == (1, 160, 160)
            assert item["image"].min() >= 0 and item["image"].max() <= 1
            config = CONFIGS[int(item["config_id"])]
            present_slots = set(item["presence"].nonzero().flatten().tolist())
            assert 1 <= len(present_slots) <= len(expected[config]), (config, present_slots)
            assert present_slots.issubset(expected[config])
            for k, count in (("type", 5), ("size", 6), ("color", 10)):
                for slot in range(9):
                    label = int(item[k][slot])
                    if slot not in present_slots:
                        assert label == -100
                    else:
                        assert 0 <= label < count

    model = MixedRavenCNN().eval()
    with torch.inference_mode():
        x = torch.zeros(1, 1, 160, 160)
        logits = model(x)
        for key, n in (("presence", 2), ("type", 5), ("size", 6), ("color", 10)):
            assert logits[key].shape == (1, 9, n)
        probs = model.predict_proba(x)
        for name, p in probs.items():
            assert torch.allclose(p.sum(dim=-1), torch.ones(1, 9), atol=1e-5), name
    print("CONTROLES OK : labels, positions, dimensions et Softmax.")


if __name__ == "__main__":
    main()