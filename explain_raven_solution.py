#!/usr/bin/env python3
"""
Explique la solution d'une matrice RAVEN de manière pédagogique

Usage:
    python explain_raven_solution.py <path_to_npz_file>
    
Example:
    python explain_raven_solution.py data/test-10/center_single/RAVEN_0_train.npz
"""

import numpy as np
import xml.etree.ElementTree as ET
import sys
import os

# Attributs à analyser
ATTRIBUTES = ['Type', 'Size', 'Color', 'Angle']

# Noms des règles
RULE_TYPES = {
    0: "Constant",
    1: "Progression",
    2: "Arithmetic",
    3: "Distribute_Three"
}

def load_xml_attributes(xml_path):
    """Charge les attributs depuis le fichier XML"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    panels_elem = root.find('Panels')
    
    panels = []
    for panel in panels_elem.findall('Panel'):
        struct = panel.find('Struct')
        component = struct.find('Component')
        layout = component.find('Layout')
        entity = layout.find('Entity')
        
        attrs = {}
        for attr_name in ATTRIBUTES:
            attr_value = entity.get(attr_name)
            if attr_value is not None:
                attrs[attr_name] = int(attr_value)
        panels.append(attrs)
    
    return panels

def detect_row_rule(values):
    """
    Détecte la règle appliquée sur une ligne (3 valeurs)

    Returns:
        (rule_name, explanation, prediction)
    """
    v0, v1, v2 = values

    # Constant
    if v0 == v1 == v2:
        return "Constant", f"{v0} = {v1} = {v2}", v2

    # Progression
    diff1 = v1 - v0
    diff2 = v2 - v1
    if diff1 == diff2:
        if abs(diff1) == 1:
            return "Progression", f"{v0} → {v1} → {v2} ({diff1:+d})", v2 + diff1
        elif diff1 == 0:
            return "Constant", f"{v0} = {v1} = {v2}", v2
        else:
            return "Arithmetic", f"{v0} → {v1} → {v2} ({diff1:+d})", v2 + diff1

    # Distribute_Three
    unique_vals = sorted(set(values))
    if len(unique_vals) == 3:
        # Find the missing value to complete the set
        return "Distribute_Three", f"{{{'  '.join(map(str, unique_vals))}}}", None

    return "Unknown", f"{v0} → {v1} → {v2}", None

def resolve_ambiguous_rule(row1_values, row2_values):
    """
    Résout l'ambiguïté entre Progression et Distribute_Three
    en comparant les deux lignes.

    Returns:
        (final_rule_name, explanation)
    """
    rule1, expl1, pred1 = detect_row_rule(row1_values)
    rule2, expl2, pred2 = detect_row_rule(row2_values)

    # Si les deux lignes ont la même règle, c'est clair
    if rule1 == rule2:
        return rule1, [expl1, expl2]

    # Si une ligne est Progression et l'autre Distribute_Three,
    # vérifier si c'est vraiment Distribute_Three déguisé
    if (rule1 == "Progression" and rule2 == "Distribute_Three") or \
       (rule1 == "Distribute_Three" and rule2 == "Progression"):
        # Vérifier si les deux lignes partagent le même set de valeurs
        set1 = set(row1_values)
        set2 = set(row2_values)
        if set1 == set2 and len(set1) == 3:
            # C'est Distribute_Three avec permutations circulaires
            return "Distribute_Three", [f"{{{'  '.join(map(str, sorted(set1)))}}} (permutation)",
                                        f"{{{'  '.join(map(str, sorted(set2)))}}} (permutation)"]

    # Sinon, retourner la première règle avec avertissement
    return rule1, [expl1, expl2]

def predict_from_two_values(v0, v1, rule_name, all_values_in_context):
    """Prédit la 3ème valeur à partir de 2 valeurs et du nom de la règle"""
    
    if rule_name == "Constant":
        return v1, f"{v0} = {v1} = {v1}"
    
    elif rule_name == "Progression":
        diff = v1 - v0
        pred = v1 + diff
        return pred, f"{v0} → {v1} → {pred} ({diff:+d})"
    
    elif rule_name == "Arithmetic":
        diff = v1 - v0
        pred = v1 + diff
        return pred, f"{v0} → {v1} → {pred} ({diff:+d})"
    
    elif rule_name == "Distribute_Three":
        # Find which values are used
        used = {v0, v1}
        # Find the set of 3 values used in other rows
        unique_vals = set(all_values_in_context)
        if len(unique_vals) == 3:
            missing = unique_vals - used
            if len(missing) == 1:
                pred = list(missing)[0]
                return pred, f"{{{v0}, {v1}}} → {pred} (complète {{{', '.join(map(str, sorted(unique_vals)))}}})"
        return None, f"{{{v0}, {v1}}} → ?"
    
    return None, "?"

def explain_solution(npz_path):
    """Explique la solution d'une matrice RAVEN"""
    
    # Load NPZ
    data = np.load(npz_path)
    target = int(data['target'])
    meta_target = data['meta_target']
    
    # Load XML
    xml_path = npz_path.replace('.npz', '.xml')
    if not os.path.exists(xml_path):
        print(f"❌ Fichier XML non trouvé: {xml_path}")
        return
    
    panels = load_xml_attributes(xml_path)
    
    print("="*80)
    print(f"📂 Fichier: {os.path.basename(npz_path)}")
    print("="*80)
    
    # Show context
    print("\n📊 CONTEXTE (8 panneaux):")
    print("Panel | " + " | ".join(f"{attr:5s}" for attr in ATTRIBUTES if attr in panels[0]))
    print("-" * 50)
    for i in range(8):
        values = [str(panels[i].get(attr, 'N/A')).rjust(5) for attr in ATTRIBUTES if attr in panels[0]]
        row_marker = f"  ← Ligne {i//3 + 1}" if i % 3 == 0 else ""
        print(f"  {i}   | " + " | ".join(values) + row_marker)
    
    # Analyze each row to detect rules
    print("\n" + "="*80)
    print("🔍 DÉTECTION DES RÈGLES (ligne par ligne)")
    print("="*80)
    
    detected_rules = {}
    
    for attr_name in ATTRIBUTES:
        if attr_name not in panels[0]:
            continue

        print(f"\n📌 {attr_name}:")

        # Get values for rows 1 and 2
        row1_values = [panels[i][attr_name] for i in [0, 1, 2]]
        row2_values = [panels[i][attr_name] for i in [3, 4, 5]]

        # Resolve ambiguous rules
        final_rule, explanations = resolve_ambiguous_rule(row1_values, row2_values)

        print(f"   Ligne 1: {explanations[0]:40s}")
        print(f"   Ligne 2: {explanations[1]:40s}")
        print(f"   → Règle détectée: {final_rule} ✓")

        detected_rules[attr_name] = final_rule
    
    # Predict missing panel
    print("\n" + "="*80)
    print("🎯 PRÉDICTION POUR LA CASE MANQUANTE [2,2]")
    print("="*80)
    
    predictions = {}
    
    for attr_name in ATTRIBUTES:
        if attr_name not in panels[0]:
            continue
        
        # Get values from row 3
        v0 = panels[6][attr_name]
        v1 = panels[7][attr_name]
        
        # Get all values in context for this attribute
        all_values = [panels[i][attr_name] for i in range(8)]
        
        rule_name = detected_rules[attr_name]
        pred, explanation = predict_from_two_values(v0, v1, rule_name, all_values)
        
        predictions[attr_name] = pred
        print(f"\n{attr_name}:")
        print(f"   Ligne 3: {explanation}")
        if pred is not None:
            print(f"   → Prédiction: {pred}")
        else:
            print(f"   → Impossible de prédire")
    
    # Show candidates
    print("\n" + "="*80)
    print("📊 CANDIDATS")
    print("="*80)
    
    print("\nCandid. | " + " | ".join(f"{attr:5s}" for attr in ATTRIBUTES if attr in panels[0]) + " | Score")
    print("-" * 70)
    
    for i in range(8, 16):
        values = [str(panels[i].get(attr, 'N/A')).rjust(5) for attr in ATTRIBUTES if attr in panels[0]]
        
        # Calculate score
        score = 0
        for attr in ATTRIBUTES:
            if attr in predictions and predictions[attr] is not None:
                if panels[i].get(attr) == predictions[attr]:
                    score += 1
        
        total_attrs = len([a for a in ATTRIBUTES if a in predictions and predictions[a] is not None])
        marker = " ← RÉPONSE ✓" if i == 8 + target else ""
        print(f"   {i-8}    | " + " | ".join(values) + f" | {score}/{total_attrs}{marker}")
    
    print(f"\n✅ Réponse correcte: Candidat {target}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python explain_raven_solution.py <path_to_npz_file>")
        print("Example: python explain_raven_solution.py data/test-10/center_single/RAVEN_0_train.npz")
        sys.exit(1)
    
    npz_path = sys.argv[1]
    
    if not os.path.exists(npz_path):
        print(f"❌ Fichier non trouvé: {npz_path}")
        sys.exit(1)
    
    explain_solution(npz_path)

