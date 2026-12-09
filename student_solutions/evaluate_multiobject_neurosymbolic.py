
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
import torch

from models.multiobject_cnn import MultiObjectCNN
from evaluate_multiobject_symbolic import solve


def predict_panels(model, images):

    # images : [16, 160, 160]
    tensor = (
        torch.from_numpy(images.copy())
        .float()
        .unsqueeze(1)
        / 255.0
    )

    with torch.no_grad():
        outputs = model(tensor)

    # Une prediction par emplacement
    predictions = {
        key: outputs[key].argmax(dim=-1).cpu().tolist()
        for key in ("presence", "type", "size", "color")
    }

    panels = []

    for i in range(16):

        objects = []
        positions = set()

        for slot in range(4):

            if predictions["presence"][i][slot] == 0:
                continue

            positions.add(slot)

            objects.append({
                # Type : PyTorch 0..4 -> XML 1..5
                "Type": predictions["type"][i][slot] + 1,
                "Size": predictions["size"][i][slot],
                "Color": predictions["color"][i][slot]
            })

        panel = {
            "Number": len(objects),
            "Position": frozenset(positions)
        }

        # Construire exactement la representation
        # attendue par le solveur symbolique.
        for attr in ("Type", "Size", "Color"):

            values = [obj[attr] for obj in objects]

            unique = set(values)

            panel[attr] = (
                next(iter(unique))
                if len(unique) == 1
                else None
            )

            panel[f"{attr}_signature"] = tuple(
                sorted(values)
            )

        panels.append(panel)

    return panels


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        default="data/distribute_four_300"
    )

    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="val"
    )

    parser.add_argument(
        "--checkpoint",
        default="outputs/multiobject_cnn_aligned_300_best.pt"
    )

    args = parser.parse_args()

    model = MultiObjectCNN()

    model.load_state_dict(
        torch.load(
            args.checkpoint,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    folder = Path(args.data_dir) / "distribute_four"

    files = sorted(
        folder.glob(f"*_{args.split}.npz")
    )

    if not files:
        raise FileNotFoundError(
            f"Aucun puzzle trouve dans {folder}"
        )

    correct = 0
    incorrect = 0
    unresolved = 0

    statuses = Counter()
    failures = []

    for npz_path in files:

        with np.load(npz_path) as data:
            images = data["image"].copy()
            target = int(data["target"].item())

        # Etape 1 : perception neuronale
        panels = predict_panels(model, images)

        # Etape 2 : raisonnement symbolique
        answer, status, rules = solve(panels)

        statuses[status] += 1

        # target sert seulement a l'evaluation,
        # jamais au raisonnement.
        if answer is None:
            unresolved += 1

        elif answer == target:
            correct += 1

        else:
            incorrect += 1

        if answer != target and len(failures) < 10:
            failures.append({
                "puzzle": npz_path.name,
                "prediction": answer,
                "target": target,
                "status": status,
                "rules": rules
            })

    total = len(files)
    answered = correct + incorrect

    print("\n=== EVALUATION NEURO-SYMBOLIQUE MULTI-OBJETS ===")

    print("Dataset :", args.data_dir)
    print("Split :", args.split)
    print("Checkpoint :", args.checkpoint)
    print("Puzzles :", total)

    print("\nCorrects :", correct)
    print("Incorrects :", incorrect)
    print("Non resolus :", unresolved)

    print(
        f"\nAccuracy globale : "
        f"{100 * correct / total:.2f}%"
    )

    print(
        f"Couverture : "
        f"{100 * answered / total:.2f}%"
    )

    if answered:
        print(
            f"Precision parmi les reponses donnees : "
            f"{100 * correct / answered:.2f}%"
        )

    print("\nStatuts :", dict(statuses))

    print("\n=== PREMIERS ECHECS ===")

    for failure in failures:
        print("\nPuzzle :", failure["puzzle"])
        print("Prediction :", failure["prediction"])
        print("Reponse reelle :", failure["target"])
        print("Statut :", failure["status"])
        print("Regles :", failure["rules"])


if __name__ == "__main__":
    main()
