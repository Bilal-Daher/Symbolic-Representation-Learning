"""Evaluation independante des trois configurations (CNN et puzzle complet).

IMPORTANT : XML utilise ici seulement pour la metrique CNN via MixedRavenDataset.
Pour la resolution neuro-symbolique, seul le .npz fournit les images.
Le target est lu exclusivement apres la prediction, pour calculer l'accuracy.
"""
# Les scripts de ce dossier sont voisins de models/ et utils/.
# Ajouter student_solutions/ aux chemins d'import pour les executer directement.
import sys
from pathlib import Path

STUDENT_SOLUTIONS = Path(__file__).resolve().parents[1]
if str(STUDENT_SOLUTIONS) not in sys.path:
    sys.path.insert(0, str(STUDENT_SOLUTIONS))


import argparse
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.mixed_raven_cnn import MixedRavenCNN
from utils.mixed_raven_dataset import CONFIGS, SLOT_MAPS, MixedRavenDataset
from train_mixed_raven_cnn import run_epoch
from mixed_raven_rules import labels_to_panel, solve_puzzle


def infer_puzzle(model, images, device, configuration):
    tensor = torch.from_numpy(images.copy()).float().unsqueeze(1).to(device) / 255.0
    with torch.inference_mode():
        # Softmax donne toutes les probabilites, puis Argmax selectionne une classe.
        probabilities = model.predict_proba(tensor)
    cls = {a: p.argmax(dim=-1).cpu().numpy() for a, p in probabilities.items()}
    # La configuration est connue : ses emplacements impossibles sont vides.
    invalid = sorted(set(range(9)) - set(SLOT_MAPS[configuration].values()))
    cls["presence"][:, invalid] = 0
    panels = [labels_to_panel({a: cls[a][i] for a in cls}) for i in range(16)]
    return panels, probabilities


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/iraven_3x1000")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--checkpoint", default="outputs/mixed_raven_3x1000_best.pt")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--show-probabilities", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    model = MixedRavenCNN().to(device)
    saved = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    print(f"Checkpoint : {args.checkpoint} (meilleure epoque : {saved['epoch']})")

    # 1. Metrique CNN : les XML servent UNIQUEMENT aux labels de reference.
    dataset = MixedRavenDataset(args.data_dir, args.split)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    cnn = run_epoch(model, loader, criterion, device)
    print("\n=== RECONNAISSANCE VISUELLE (Panel Exact Match) ===")
    for config in ("all", *CONFIGS):
        met = cnn[config]
        print(f"{config}: exact={met['exact']:.2f}%, presence={met['presence']:.2f}%, type={met['type']:.2f}%, size={met['size']:.2f}%, color={met['color']:.2f}%")

    # 2. Raisonnement : ne lit AUCUN XML. target sert uniquement au score.
    print("\n=== RESOLUTION NEURO-SYMBOLIQUE (images -> Softmax -> regles) ===")
    for config in CONFIGS:
        folder = Path(args.data_dir) / config
        paths = sorted(folder.glob(f"*_{args.split}.npz"))
        correct = incorrect = abstained = 0
        status_counts = Counter()
        first_errors = []
        for index, path in enumerate(paths):
            with np.load(path, allow_pickle=False) as data:
                images = data["image"].copy()
                target = int(data["target"].item())
            panels, probabilities = infer_puzzle(model, images, device, config)
            answer, status, _ = solve_puzzle(panels, config)
            status_counts[status] += 1
            if answer is None:
                abstained += 1
            elif answer == target:
                correct += 1
            else:
                incorrect += 1
            if answer != target and len(first_errors) < 3:
                first_errors.append(f"{path.name}: pred={answer}, vrai={target}, statut={status}")
            if args.show_probabilities and index == 0:
                # Exemple du premier slot autorise dans cette configuration.
                slot = min(SLOT_MAPS[config].values())
                p = probabilities["type"][0, slot].detach().cpu().numpy()
                print(f"  {config} | exemple Softmax Type panel0 slot{slot}: {np.round(p, 3).tolist()}")
        n = len(paths)
        if not n:
            raise FileNotFoundError(f"Aucun .npz '{args.split}' dans {folder}")
        print(f"{config}: {correct}/{n} corrects ({100*correct/n:.2f}% global), {incorrect} incorrects, {abstained} abstentions")
        print("  Statuts :", dict(status_counts))
        for error in first_errors:
            print("  Exemple non resolu/incorrect :", error)


if __name__ == "__main__":
    main()