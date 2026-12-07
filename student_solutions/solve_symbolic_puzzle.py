
import numpy as np
import xml.etree.ElementTree as ET
from pathlib import Path


# 1. Charger un puzzle
folder = Path("data/type_300/center_single")

npz_path = folder / "RAVEN_0_train.npz"
xml_path = npz_path.with_suffix(".xml")

root = ET.parse(xml_path).getroot()
panels = list(root.iter("Panel"))

attributes = ["Type", "Size", "Color"]


# 2. Extraire les attributs de chaque case
def extract_attributes(panel):
    entity = next(panel.iter("Entity"))

    return {
        attr: int(entity.get(attr))
        for attr in attributes
    }


context = [
    extract_attributes(panel)
    for panel in panels[:8]
]

candidates = [
    extract_attributes(panel)
    for panel in panels[8:16]
]


# 3. Identifier une règle à partir du contexte
def infer_rule(attribute):

    values = [case[attribute] for case in context]

    row1 = values[0:3]
    row2 = values[3:6]
    row3 = values[6:8]

    # Règle Constant : même valeur dans chaque ligne
    if (
        len(set(row1)) == 1
        and len(set(row2)) == 1
        and row3[0] == row3[1]
    ):
        return "Constant", row3[0]

    # Règle Progression : même incrément
    step = row1[1] - row1[0]

    if (
        row1[2] - row1[1] == step
        and row2[1] - row2[0] == step
        and row2[2] - row2[1] == step
        and row3[1] - row3[0] == step
    ):
        return "Progression", row3[1] + step

    # Règle Distribute_Three :
    # Chaque ligne contient les mêmes 3 valeurs
    values_set = set(row1)

    if (
        len(values_set) == 3
        and set(row2) == values_set
        and len(set(row3)) == 2
        and set(row3).issubset(values_set)
    ):
        missing = values_set - set(row3)

        if len(missing) == 1:
            return "Distribute_Three", missing.pop()

    return "Unknown", None


# 4. Déduire les attributs manquants
expected = {}

print("=== RÈGLES DÉDUITES ===")

for attr in attributes:
    rule, predicted_value = infer_rule(attr)

    expected[attr] = predicted_value

    print(
        f"{attr}: règle={rule}, "
        f"valeur attendue={predicted_value}"
    )


# 5. Comparer les 8 réponses possibles
print("\n=== CANDIDATS ===")

matching_candidates = []

for i, candidate in enumerate(candidates):

    # Tous les attributs doivent correspondre
    match = all(
        expected[attr] is not None
        and candidate[attr] == expected[attr]
        for attr in attributes
    )

    print(
        f"Candidat {i}: {candidate} "
        f"=> {'MATCH' if match else 'NON'}"
    )

    if match:
        matching_candidates.append(i)


# 6. Prédiction
print("\n=== PRÉDICTION ===")

if len(matching_candidates) == 1:
    prediction = matching_candidates[0]
    print("Réponse prédite :", prediction)
else:
    prediction = None
    print(
        "Réponse ambiguë ou règle non identifiée :",
        matching_candidates
    )


# 7. Vérification finale seulement
with np.load(npz_path) as data:
    target = int(data["target"].item())

print("Réponse réelle :", target)

if prediction is not None:
    print("Correct :", prediction == target)
