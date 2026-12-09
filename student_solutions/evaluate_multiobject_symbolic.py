import ast
from utils.multiobject_dataset import MultiObjectDataset

import argparse
from pathlib import Path
from collections import Counter
import xml.etree.ElementTree as ET

import numpy as np


ATTRIBUTES = ("Number", "Type", "Size", "Color")

RANGES = {
    "Number": (1, 4),
    "Type": (1, 5),
    "Size": (0, 5),
    "Color": (0, 9),
}




def read_panel(panel):

    entities = list(panel.iter("Entity"))

    positions = set()

    for entity in entities:

        bbox = ast.literal_eval(entity.get("bbox"))

        coord = (
            round(float(bbox[0]), 2),
            round(float(bbox[1]), 2)
        )

        slot = MultiObjectDataset.SLOT_MAP[coord]
        positions.add(slot)

    result = {
        "Number": len(entities),
        "Position": frozenset(positions)
    }

    for attr in ("Type", "Size", "Color"):

        values = [
            int(entity.get(attr))
            for entity in entities
        ]

        unique_values = set(values)

        # Ancienne representation :
        # une seule valeur si tous les objets
        # partagent cet attribut
        result[attr] = (
            next(iter(unique_values))
            if len(unique_values) == 1
            else None
        )

        # Nouvelle representation :
        # conserver toutes les valeurs
        # et leurs repetitions
        result[f"{attr}_signature"] = tuple(
            sorted(values)
        )

    return result


def infer_rules(values, attr):
    # Nous ne raisonnons pas encore sur
    # les attributs differents dans une case.
    if any(v is None for v in values):
        return []

    r1 = values[:3]
    r2 = values[3:6]
    r3 = values[6:8]

    options = []
    minimum, maximum = RANGES[attr]

    def add(name, value):
        if minimum <= value <= maximum:
            item = (name, value)
            if item not in options:
                options.append(item)

    # Constant
    if (
        len(set(r1)) == 1
        and len(set(r2)) == 1
        and r3[0] == r3[1]
    ):
        add("Constant", r3[0])

    # Progression
    step = r1[1] - r1[0]

    if (
        r1[2] - r1[1] == step
        and r2[1] - r2[0] == step
        and r2[2] - r2[1] == step
        and r3[1] - r3[0] == step
    ):
        add("Progression", r3[1] + step)

    # Distribute_Three
    values_set = set(r1)

    if (
        len(values_set) == 3
        and set(r2) == values_set
        and len(set(r3)) == 2
        and set(r3).issubset(values_set)
    ):
        missing = values_set - set(r3)

        if len(missing) == 1:
            add("Distribute_Three", next(iter(missing)))

    # Arithmetic
    if attr in ("Number", "Size", "Color"):
        offset = 1 if attr == "Size" else 0

        for sign, name in [
            (1, "Arithmetic(+)"),
            (-1, "Arithmetic(-)")
        ]:
            def operation(row):
                return (
                    (row[0] + offset)
                    + sign * (row[1] + offset)
                    - offset
                )

            if (
                operation(r1) == r1[2]
                and operation(r2) == r2[2]
            ):
                add(name, operation(r3))

    return options



def infer_position_rules(values):

    row1 = values[:3]
    row2 = values[3:6]
    row3 = values[6:8]

    options = []

    def add(name, value):
        value = frozenset(value)

        if value and (name, value) not in options:
            options.append((name, value))

    # Constant
    if (
        len(set(row1)) == 1
        and len(set(row2)) == 1
        and row3[0] == row3[1]
    ):
        add("Constant", row3[0])

    # Distribute_Three
    reference = set(row1)

    if (
        len(reference) == 3
        and set(row2) == reference
        and len(set(row3)) == 2
        and set(row3).issubset(reference)
    ):
        missing = reference - set(row3)

        if len(missing) == 1:
            add("Distribute_Three", next(iter(missing)))

    # Progression : decalage circulaire des positions
    # Tester les decalages possibles sur 4 emplacements
    for step in (1, 2, 3):

        def shift(positions):
            return frozenset(
                (slot + step) % 4
                for slot in positions
            )

        consistent = all(
            shift(row[0]) == row[1]
            and shift(row[1]) == row[2]
            for row in (row1, row2)
        )

        if consistent and shift(row3[0]) == row3[1]:
            predicted = shift(row3[1])

            add(
                f"Progression(shift={step})",
                predicted
            )



    # Arithmetic sur des ensembles de positions
    operations = {
        "Arithmetic(Union)": lambda a, b: a | b,
        "Arithmetic(Difference)": lambda a, b: a - b
    }

    for name, operation in operations.items():

        if (
            operation(row1[0], row1[1]) == row1[2]
            and operation(row2[0], row2[1]) == row2[2]
        ):
            add(
                name,
                operation(row3[0], row3[1])
            )

    return options


def infer_constant_signature(values):

    row1 = values[:3]
    row2 = values[3:6]
    row3 = values[6:8]

    # Les collections doivent rester identiques
    # a l'interieur de chaque ligne.
    if (
        row1[0] == row1[1] == row1[2]
        and row2[0] == row2[1] == row2[2]
        and row3[0] == row3[1]
    ):
        return [
            ("ConstantMultiset", row3[0])
        ]

    return []


def solve(panels):

    context = panels[:8]
    candidates = panels[8:16]

    rules = {}

    # 1. Regles sur Number, Type, Size, Color
    for attr in ATTRIBUTES:
        values = [panel[attr] for panel in context]
        rules[attr] = infer_rules(values, attr)

    # 2. Regles sur Position
    position_values = [
        panel["Position"] for panel in context
    ]

    rules["Position"] = infer_position_rules(
        position_values
    )

    # Regles Constant sur les collections
    # d'attributs des objets
    for attr in ("Type", "Size", "Color"):

        key = f"{attr}_signature"

        values = [
            panel[key]
            for panel in context
        ]

        rules[key] = infer_constant_signature(
            values
        )


    # 3. Contraintes disponibles
    active = {
        attr: {value for _, value in options}
        for attr, options in rules.items()
        if options
    }

    def find_matches(constraints):
        return [
            i
            for i, candidate in enumerate(candidates)
            if all(
                candidate[attr] in values
                for attr, values in constraints.items()
            )
        ]

    if not active:
        return None, "no_rule", rules

    # 4. Detecter la contradiction Number / Position
    if "Number" in active and "Position" in active:

        number_values = active["Number"]

        position_counts = {
            len(positions)
            for positions in active["Position"]
        }

        conflict = not (
            number_values & position_counts
        )

        if conflict:

            # Hypothese A : Number est fiable
            number_constraints = {
                attr: values
                for attr, values in active.items()
                if attr != "Position"
            }

            # Hypothese B : Position est fiable
            position_constraints = {
                attr: values
                for attr, values in active.items()
                if attr != "Number"
            }

            number_matches = find_matches(
                number_constraints
            )

            position_matches = find_matches(
                position_constraints
            )

            # Une seule branche trouve une
            # reponse unique, l'autre aucune.
            if len(number_matches) == 1 and not position_matches:
                return (
                    number_matches[0],
                    "unique_number_branch",
                    rules
                )

            if len(position_matches) == 1 and not number_matches:
                return (
                    position_matches[0],
                    "unique_position_branch",
                    rules
                )

            # Deux branches donnent la meme
            # reponse unique.
            if (
                len(number_matches) == 1
                and number_matches == position_matches
            ):
                return (
                    number_matches[0],
                    "unique_both_branches",
                    rules
                )

            # Desaccord : ne pas inventer
            # une certitude.
            return None, "structural_conflict", rules

    # 5. Raisonnement normal
    matches = find_matches(active)

    if len(matches) == 1:
        return matches[0], "unique", rules

    if not matches:
        return None, "no_match", rules

    return None, "ambiguous", rules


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

    args = parser.parse_args()

    folder = Path(args.data_dir) / "distribute_four"
    files = sorted(folder.glob(f"*_{args.split}.xml"))

    if not files:
        raise FileNotFoundError(folder)

    correct = 0
    wrong = 0
    unresolved = 0
    statuses = Counter()
    failures = []

    for xml_path in files:
        root = ET.parse(xml_path).getroot()

        panels = [
            read_panel(panel)
            for panel in root.iter("Panel")
        ]

        if len(panels) != 16:
            raise ValueError(xml_path)

        prediction, status, rules = solve(panels)
        statuses[status] += 1

        with np.load(xml_path.with_suffix(".npz")) as data:
            target = int(data["target"].item())

        if prediction is None:
            unresolved += 1
        elif prediction == target:
            correct += 1
        else:
            wrong += 1

        if prediction != target and len(failures) < 5:
            failures.append((
                xml_path.name,
                prediction,
                target,
                status,
                rules
            ))

    total = len(files)

    print("\n=== SOLVEUR SYMBOLIQUE MULTI-OBJETS ===")
    print("Puzzles :", total)
    print("Corrects :", correct)
    print("Incorrects :", wrong)
    print("Non resolus :", unresolved)
    print(f"Accuracy globale : {100*correct/total:.2f}%")
    print("Statuts :", dict(statuses))

    print("\n=== PREMIERS ECHECS ===")
    for failure in failures:
        print("\n", failure)


if __name__ == "__main__":
    main()
