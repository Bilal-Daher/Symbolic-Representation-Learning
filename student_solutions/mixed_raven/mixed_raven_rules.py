"""Raisonnement symbolique sur les trois configurations.

- distribute_four : reutilise le solveur historique valide sur les 4 slots.
- center_single et distribute_nine : extension EXPERIMENTALE des regles;
  ne pas annoncer qu'elle recouvre toutes les regles du generateur.
"""
# Les scripts de ce dossier sont voisins de models/ et utils/.
# Ajouter student_solutions/ aux chemins d'import pour les executer directement.
import sys
from pathlib import Path

STUDENT_SOLUTIONS = Path(__file__).resolve().parents[1]
if str(STUDENT_SOLUTIONS) not in sys.path:
    sys.path.insert(0, str(STUDENT_SOLUTIONS))



from utils.mixed_raven_dataset import SLOT_MAPS

ATTRIBUTES = ("Number", "Type", "Size", "Color")
RANGES = {"Type": (1, 5), "Size": (0, 5), "Color": (0, 9)}


def labels_to_panel(labels):
    """Convertit les indices des classes CNN en representation symbolique."""
    positions = [slot for slot in range(9) if int(labels["presence"][slot]) == 1]
    result = {"Number": len(positions), "Position": frozenset(positions)}
    for key, name, offset in (("type", "Type", 1), ("size", "Size", 0), ("color", "Color", 0)):
        values = [int(labels[key][slot]) + offset for slot in positions]
        distinct = set(values)
        result[name] = next(iter(distinct)) if len(distinct) == 1 else None
        result[name + "_signature"] = tuple(sorted(values))
    return result


def infer_numeric(values, attribute, max_objects):
    if any(v is None for v in values):
        return []
    row1, row2, row3 = values[:3], values[3:6], values[6:8]
    low, high = (1, max_objects) if attribute == "Number" else RANGES[attribute]
    out = []

    def add(rule, pred):
        if low <= pred <= high and (rule, pred) not in out:
            out.append((rule, pred))

    if len(set(row1)) == len(set(row2)) == len(set(row3)) == 1:
        add("Constant", row3[0])
    delta = row1[1] - row1[0]
    if all(r[1]-r[0] == delta and r[2]-r[1] == delta for r in (row1, row2)) and row3[1]-row3[0] == delta:
        add("Progression", row3[1] + delta)
    ref = set(row1)
    if len(ref) == 3 and set(row2) == ref and len(set(row3)) == 2 and set(row3).issubset(ref):
        add("Distribute_Three", next(iter(ref - set(row3))))
    if attribute in ("Number", "Size", "Color"):
        offset = 1 if attribute == "Size" else 0
        for sign, name in ((1, "Arithmetic(+)"), (-1, "Arithmetic(-)")):
            operation = lambda r: r[0] + offset + sign * (r[1] + offset) - offset
            if operation(row1) == row1[2] and operation(row2) == row2[2]:
                add(name, operation(row3))
    return out


def infer_position(values, allowed_slots):
    row1, row2, row3 = values[:3], values[3:6], values[6:8]
    out = []

    def add(rule, pred):
        pred = frozenset(pred)
        if pred and (rule, pred) not in out:
            out.append((rule, pred))

    if len(set(row1)) == len(set(row2)) == len(set(row3)) == 1:
        add("Constant", row3[0])
    ref = set(row1)
    if len(ref) == 3 and set(row2) == ref and len(set(row3)) == 2 and set(row3).issubset(ref):
        add("Distribute_Three", next(iter(ref - set(row3))))

    slots = sorted(set(allowed_slots))
    if len(slots) > 1:
        slot_index = {slot: i for i, slot in enumerate(slots)}
        for step in range(1, len(slots)):
            def shift(positions):
                return frozenset(slots[(slot_index[s] + step) % len(slots)] for s in positions)
            if all(shift(r[0]) == r[1] and shift(r[1]) == r[2] for r in (row1, row2)) and shift(row3[0]) == row3[1]:
                add(f"Progression(shift={step})", shift(row3[1]))

    for name, operation in (("Arithmetic(Union)", lambda a, b: a | b),
                            ("Arithmetic(Difference)", lambda a, b: a - b)):
        if operation(row1[0], row1[1]) == row1[2] and operation(row2[0], row2[1]) == row2[2]:
            add(name, operation(row3[0], row3[1]))
    return out


def infer_signature_constant(values):
    r1, r2, r3 = values[:3], values[3:6], values[6:8]
    if r1[0] == r1[1] == r1[2] and r2[0] == r2[1] == r2[2] and r3[0] == r3[1]:
        return [("ConstantMultiset", r3[0])]
    return []


def generic_solve(panels, configuration):
    context, candidates = panels[:8], panels[8:16]
    slots = sorted(SLOT_MAPS[configuration].values())
    rules = {a: infer_numeric([p[a] for p in context], a, len(slots)) for a in ATTRIBUTES}
    rules["Position"] = infer_position([p["Position"] for p in context], slots)
    for a in ("Type", "Size", "Color"):
        key = a + "_signature"
        rules[key] = infer_signature_constant([p[key] for p in context])
    active = {a: {v for _, v in options} for a, options in rules.items() if options}
    if not active:
        return None, "no_rule", rules

    def matches(constraints):
        return [i for i, c in enumerate(candidates)
                if all(c[attr] in expected for attr, expected in constraints.items())]

    if "Number" in active and "Position" in active:
        counts = {len(s) for s in active["Position"]}
        if not (active["Number"] & counts):
            by_number = matches({a: v for a, v in active.items() if a != "Position"})
            by_position = matches({a: v for a, v in active.items() if a != "Number"})
            if len(by_number) == 1 and not by_position:
                return by_number[0], "unique_number_branch", rules
            if len(by_position) == 1 and not by_number:
                return by_position[0], "unique_position_branch", rules
            if len(by_number) == len(by_position) == 1 and by_number == by_position:
                return by_number[0], "unique_both_branches", rules
            return None, "structural_conflict", rules
        active["Number"] &= counts

    possibilities = matches(active)
    if len(possibilities) == 1:
        return possibilities[0], "unique", rules
    if not possibilities:
        return None, "no_match", rules
    return None, "ambiguous", rules


def solve_puzzle(panels, configuration):
    if len(panels) != 16:
        raise ValueError(f"16 panels attendus, recu {len(panels)}")
    if configuration == "distribute_four":
        # Le solveur historique utilise la grille 2x2 numerotee 0,1,2,3.
        from evaluate_multiobject_symbolic import solve as solve_four
        old_index = {0: 0, 2: 1, 6: 2, 8: 3}
        mapped = []
        for panel in panels:
            converted = dict(panel)
            converted["Position"] = frozenset(old_index[s] for s in panel["Position"])
            mapped.append(converted)
        return solve_four(mapped)
    return generic_solve(panels, configuration)