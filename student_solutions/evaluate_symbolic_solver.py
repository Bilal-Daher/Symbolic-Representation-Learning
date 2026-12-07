
import argparse
import numpy as np
import xml.etree.ElementTree as ET

from pathlib import Path
from collections import Counter


ATTRIBUTES = ["Type", "Size", "Color"]


# 1. Lire les arguments
parser = argparse.ArgumentParser()

parser.add_argument(
    "--data-dir",
    default="data/type_300"
)

parser.add_argument(
    "--split",
    default="test",
    choices=["train", "val", "test"]
)

args = parser.parse_args()


# 2. Extraire les attributs d'un panneau
def extract_attributes(panel):

    entities = list(panel.iter("Entity"))

    if len(entities) != 1:
        raise ValueError(
            f"Nombre d'entités inattendu : {len(entities)}"
        )

    entity = entities[0]

    return {
        attr: int(entity.get(attr))
        for attr in ATTRIBUTES
    }


# 3. Identifier la règle pour un attribut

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


# 4. Résoudre un puzzle
def solve_puzzle(xml_path):

    root = ET.parse(xml_path).getroot()
    panels = list(root.iter("Panel"))

    if len(panels) != 16:
        raise ValueError(
            f"{xml_path.name}: {len(panels)} panneaux"
        )

    context = [
        extract_attributes(panel)
        for panel in panels[:8]
    ]

    candidates = [
        extract_attributes(panel)
        for panel in panels[8:16]
    ]


    # Conserver toutes les hypothèses compatibles
    rules = {}

    for attr in ATTRIBUTES:
        values = [case[attr] for case in context]

        rules[attr] = infer_rule_options(
            values, attr
        )

    # Impossible de déduire un attribut
    if any(not options for options in rules.values()):
        return None, rules, "unknown_rule"

    # Comparer les candidats à toutes les hypothèses
    matches = []

    for i, candidate in enumerate(candidates):

        compatible = all(
            any(
                candidate[attr] == predicted
                for rule_name, predicted in rules[attr]
            )
            for attr in ATTRIBUTES
        )

        if compatible:
            matches.append(i)

    if len(matches) == 1:
        return matches[0], rules, "unique"

    if len(matches) == 0:
        return None, rules, "no_match"

    return None, rules, "ambiguous"



# 5. Parcourir les puzzles
folder = Path(args.data_dir) / "center_single"

files = sorted(folder.glob(f"*_{args.split}.npz"))

if not files:
    raise FileNotFoundError(
        f"Aucun puzzle trouvé dans {folder}"
    )

correct = 0
wrong = 0
unresolved = 0

status_counts = Counter()
unknown_rules = Counter()
failures = []


for npz_path in files:

    xml_path = npz_path.with_suffix(".xml")

    prediction, rules, status = solve_puzzle(xml_path)

    # Target utilisé uniquement pour évaluer la prédiction
    with np.load(npz_path) as data:
        target = int(data["target"].item())

    status_counts[status] += 1

    if prediction == target:
        correct += 1

    elif prediction is None:
        unresolved += 1

        for attr, rule in rules.items():
            if not rule:
                unknown_rules[attr] += 1

        failures.append(
            (npz_path.name, prediction, target, status, rules)
        )

    else:
        wrong += 1
        failures.append(
            (npz_path.name, prediction, target, status, rules)
        )


# 6. Afficher les résultats
total = len(files)

print("\n=== ÉVALUATION SYMBOLIQUE ===")
print("Dataset :", args.data_dir)
print("Split :", args.split)
print("Nombre de puzzles :", total)

print(f"\nCorrects : {correct}/{total}")
print("Incorrects :", wrong)
print("Non résolus :", unresolved)

print(
    f"\nAccuracy globale : "
    f"{100 * correct / total:.2f}%"
)

print("\nStatuts :", dict(status_counts))
print("Règles inconnues :", dict(unknown_rules))

print("\n=== PREMIERS ÉCHECS ===")

for name, prediction, target, status, rules in failures[:10]:

    print(f"\nPuzzle : {name}")
    print("Prédiction :", prediction)
    print("Réponse réelle :", target)
    print("Statut :", status)
    print("Règles détectées :", rules)
