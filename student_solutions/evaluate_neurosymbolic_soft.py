
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
import torch

from itertools import product

from models.multi_attribute_cnn_8x8 import MultiAttributeCNN8x8


# ====================================
# 1. Configuration
# ====================================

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

parser.add_argument(
    "--checkpoint",
    default="outputs/multi_attribute_cnn_8x8_type2_best.pt"
)

args = parser.parse_args()

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

ATTRIBUTES = ["Type", "Size", "Color"]


# ====================================
# 2. Charger notre CNN entraîné
# ====================================

model = MultiAttributeCNN8x8().to(device)

model.load_state_dict(
    torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=True
    )
)

model.eval()


# ====================================
# 3. Prédire les attributs des images
# ====================================

def predict_attributes(images):

    # images : [16, 160, 160]
    if images.shape != (16, 160, 160):
        raise ValueError(
            f"Dimensions inattendues : {images.shape}"
        )

    tensor = (
        torch.from_numpy(images.copy())
        .float()
        .unsqueeze(1) / 255.0
    ).to(device)

    with torch.no_grad():
        outputs = model(tensor)

    probabilities = {
        "Type": torch.softmax(outputs["type"], dim=1).cpu(),
        "Size": torch.softmax(outputs["size"], dim=1).cpu(),
        "Color": torch.softmax(outputs["color"], dim=1).cpu()
    }

    types = outputs["type"].argmax(dim=1).cpu().tolist()
    sizes = outputs["size"].argmax(dim=1).cpu().tolist()
    colors = outputs["color"].argmax(dim=1).cpu().tolist()

    predictions = []

    for i in range(16):

        predictions.append({
            "Type": types[i] + 1,
            "Size": sizes[i],
            "Color": colors[i]
        })

    return predictions, probabilities


# ====================================
# 4. Déduire une règle symbolique
# ====================================


def infer_rule_options(values, attribute):

    row1 = values[:3]
    row2 = values[3:6]
    row3 = values[6:8]

    ranges = {
        "Type": (1, 5),
        "Size": (0, 5),
        "Color": (0, 9)
    }

    options = []

    def add_option(name, value):
        minimum, maximum = ranges[attribute]

        if minimum <= value <= maximum:
            option = (name, value)

            if option not in options:
                options.append(option)

    # 1. Constant
    if (
        len(set(row1)) == 1
        and len(set(row2)) == 1
        and row3[0] == row3[1]
    ):
        add_option("Constant", row3[0])

    # 2. Progression
    step = row1[1] - row1[0]

    if (
        row1[2] - row1[1] == step
        and row2[1] - row2[0] == step
        and row2[2] - row2[1] == step
        and row3[1] - row3[0] == step
    ):
        add_option("Progression", row3[1] + step)

    # 3. Distribute_Three
    values_set = set(row1)

    if (
        len(values_set) == 3
        and set(row2) == values_set
        and len(set(row3)) == 2
        and set(row3).issubset(values_set)
    ):
        missing = values_set - set(row3)

        if len(missing) == 1:
            add_option(
                "Distribute_Three",
                next(iter(missing))
            )

    # 4. Arithmetic
    if attribute in ("Size", "Color"):

        offset = 1 if attribute == "Size" else 0

        for sign, name in [
            (1, "Arithmetic(+)"),
            (-1, "Arithmetic(-)")
        ]:

            def operation(a, b):
                return (
                    (a + offset)
                    + sign * (b + offset)
                )

            consistent = all(
                operation(row[0], row[1])
                == row[2] + offset
                for row in (row1, row2)
            )

            if consistent:
                predicted = (
                    operation(row3[0], row3[1])
                    - offset
                )

                add_option(name, predicted)

    return options


# ====================================
# 5. Résoudre un puzzle
# ====================================


def solve_puzzle(predictions):

    context = predictions[:8]
    candidates = predictions[8:16]

    # 1. Déduire toutes les hypothèses possibles
    rules = {}

    for attr in ATTRIBUTES:

        values = [
            case[attr]
            for case in context
        ]

        rules[attr] = infer_rule_options(
            values,
            attr
        )

    # 2. Vérifier si au moins une hypothèse existe
    # pour chaque attribut
    if any(not options for options in rules.values()):
        return None, "unknown_rule", rules

    # 3. Comparer les candidats aux hypothèses
    matches = []

    for i, candidate in enumerate(candidates):

        compatible = all(
            any(
                candidate[attr] == value
                for rule_name, value in rules[attr]
            )
            for attr in ATTRIBUTES
        )

        if compatible:
            matches.append(i)

    # 4. Sélectionner la réponse uniquement
    # si un seul candidat satisfait les contraintes
    if len(matches) == 1:
        return matches[0], "unique", rules

    if len(matches) == 0:
        return None, "no_match", rules

    return None, "ambiguous", rules


def rank_candidates_soft(probabilities):

    best_hypotheses = {}

    for attr in ATTRIBUTES:

        # Probabilités CNN des 16 images
        log_probs = probabilities[attr].clamp_min(1e-12).log()

        # Deux meilleures classes pour les 8 cases du contexte
        top2 = log_probs[:8].topk(
            k=2, dim=1
        ).indices.tolist()

        possible_values = {}

        # Explorer les combinaisons possibles : 2^8 = 256
        for indices in product(*top2):

            values = [
                index + (1 if attr == "Type" else 0)
                for index in indices
            ]

            # Notre moteur symbolique existant
            options = infer_rule_options(values, attr)

            if not options:
                continue

            # Log-vraisemblance de l'interprétation
            context_score = sum(
                float(log_probs[i, index])
                for i, index in enumerate(indices)
            )

            for rule_name, expected in options:

                if (
                    expected not in possible_values
                    or context_score > possible_values[expected]
                ):
                    possible_values[expected] = context_score

        if not possible_values:
            return []

        best_hypotheses[attr] = possible_values

    # Classer les 8 candidats
    ranking = []

    for candidate_id in range(8):

        total_score = 0.0

        for attr in ATTRIBUTES:

            log_probs = probabilities[attr].clamp_min(1e-12).log()

            possibilities = best_hypotheses[attr]

            scores = []

            for value, context_score in possibilities.items():

                # Conversion des labels XML vers indices PyTorch
                index = (
                    value - 1
                    if attr == "Type"
                    else value
                )

                candidate_score = float(
                    log_probs[8 + candidate_id, index]
                )

                scores.append(
                    context_score + candidate_score
                )

            total_score += max(scores)

        ranking.append((candidate_id, total_score))

    ranking.sort(key=lambda x: x[1], reverse=True)

    return ranking


# ====================================
# 6. Évaluer tous les puzzles
# ====================================

folder = Path(args.data_dir) / "center_single"

files = sorted(
    folder.glob(f"*_{args.split}.npz")
)

if not files:
    raise FileNotFoundError(
        f"Aucun puzzle trouvé dans {folder}"
    )

correct = 0
wrong = 0
unresolved = 0

status_counts = Counter()
failures = []


for path in files:

    with np.load(path) as data:

        images = data["image"].copy()
        target = int(data["target"].item())

    # Étape perception : CNN
    predictions, probabilities = predict_attributes(images)

    # Étape raisonnement : règles
    answer, status, rules = solve_puzzle(predictions)

    # Utiliser le raisonnement probabiliste
    # seulement si le solveur strict échoue
    if answer is None:

        ranking = rank_candidates_soft(probabilities)

        if len(ranking) >= 2:

            best_id, best_score = ranking[0]
            second_id, second_score = ranking[1]

            gap = best_score - second_score

            print(f"\nPuzzle : {path.name}")
            print("Statut initial :", status)
            print("Meilleur candidat Soft :", best_id)
            print("Écart :", round(gap, 4))

            # Seuil exploratoire, non calibré
            if gap >= 2.0:

                answer = best_id
                status = "soft_recovered"

                print("Décision : Soft accepté")

            else:
                status = "soft_uncertain"
                print("Décision : abstention")

    status_counts[status] += 1

    if answer is None:
        unresolved += 1

    elif answer == target:
        correct += 1

    else:
        wrong += 1

    if answer != target:
        failures.append(
            (path.name, answer, target, status, rules)
        )


# ====================================
# 7. Résultats
# ====================================

total = len(files)
answered = correct + wrong

print("\n=== ÉVALUATION NEURO-SYMBOLIQUE SOFT ===")

print("Dataset :", args.data_dir)
print("Split :", args.split)
print("Checkpoint :", args.checkpoint)
print("Puzzles :", total)

print(f"\nCorrects : {correct}/{total}")
print("Incorrects :", wrong)
print("Non résolus :", unresolved)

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
        f"Précision parmi les réponses données : "
        f"{100 * correct / answered:.2f}%"
    )

print("\nStatuts :", dict(status_counts))

print("\n=== PREMIERS ÉCHECS ===")

for name, answer, target, status, rules in failures[:10]:

    print(f"\nPuzzle : {name}")
    print("Prédiction :", answer)
    print("Réponse réelle :", target)
    print("Statut :", status)
    print("Règles détectées :", rules)
