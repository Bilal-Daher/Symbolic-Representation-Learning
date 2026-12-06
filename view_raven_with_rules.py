#!/usr/bin/env python3
"""
Script pour visualiser les matrices RAVEN avec les règles qui les ont générées.
Permet de vérifier la cohérence entre l'affichage et les règles.

Usage:
    python view_raven_with_rules.py <path_to_npz_file> [--save output.png] [--no-answer]
"""

import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path

# Mapping des types de règles
RULE_TYPES = {
    0: "Constant",
    1: "Progression",
    2: "Arithmetic",
    3: "Distribute_Three"
}

# Mapping des attributs
ATTRIBUTES = ['Number', 'Type', 'Size', 'Color', 'Position']

def decode_rules(meta_target):
    """
    Décode les règles depuis meta_target
    
    Args:
        meta_target: array (9,) contenant les types de règles
    
    Returns:
        dict: {attribute_name: rule_type_name}
    """
    rules = {}
    for i, attr_name in enumerate(ATTRIBUTES):
        rule_idx = int(meta_target[i])
        rules[attr_name] = RULE_TYPES.get(rule_idx, f"Unknown({rule_idx})")
    return rules

def explain_rule(rule_type):
    """
    Explique ce que fait une règle
    
    Args:
        rule_type: nom du type de règle
    
    Returns:
        str: explication de la règle
    """
    explanations = {
        "Constant": "L'attribut reste constant dans chaque ligne/colonne",
        "Progression": "L'attribut augmente/diminue de 1 à chaque étape",
        "Arithmetic": "L'attribut suit une progression arithmétique (±k, k≠1)",
        "Distribute_Three": "L'attribut cycle parmi 3 valeurs différentes"
    }
    return explanations.get(rule_type, "Règle inconnue")

def show_raven_with_rules(images, target, meta_target, title="RAVEN Matrix", save_path=None, show_answer=True):
    """
    Affiche la matrice RAVEN avec les règles qui l'ont générée
    
    Args:
        images: (16, 160, 160) array - 8 context + 8 candidates
        target: index of correct answer (0-7)
        meta_target: (9,) array - rule types for each attribute
        title: plot title
        save_path: if provided, save to this path instead of showing
        show_answer: whether to highlight the correct answer
    """
    # Décoder les règles
    rules = decode_rules(meta_target)
    
    # Create figure with three sections: context, candidates, and rules
    fig = plt.figure(figsize=(18, 11))

    # Create grid spec
    gs = fig.add_gridspec(3, 10, hspace=0.4, wspace=0.4,
                          left=0.05, right=0.95, top=0.85, bottom=0.08)

    # ========== SECTION 1: CONTEXT (3x3 grid) ==========
    fig.text(0.18, 0.90, 'CONTEXTE (3×3)', ha='center', fontsize=14,
             weight='bold', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

    # Add reading direction indicators
    # Horizontal arrow (rows)
    fig.text(0.05, 0.02, '→ Lecture par LIGNES', ha='left', fontsize=11,
             weight='bold', color='darkblue', style='italic')
    # Vertical arrow (columns)
    fig.text(0.25, 0.02, '↓ Lecture par COLONNES', ha='left', fontsize=11,
             weight='bold', color='darkgreen', style='italic')

    # Display context: 3x3 grid
    context_positions = [
        (0, 0), (0, 1), (0, 2),  # Row 1
        (1, 0), (1, 1), (1, 2),  # Row 2
        (2, 0), (2, 1)           # Row 3 (only 2 images, 3rd is missing)
    ]

    for i, (row, col) in enumerate(context_positions):
        ax = fig.add_subplot(gs[row, col])
        ax.imshow(images[i], cmap='gray', vmin=0, vmax=255)
        ax.axis('on')  # Show axes for position reference
        ax.set_xticks([])
        ax.set_yticks([])
        # Add thick border around each image
        for spine in ax.spines.values():
            spine.set_edgecolor('darkblue')
            spine.set_linewidth(3)
            spine.set_visible(True)
        # Add panel number
        ax.text(0.05, 0.95, f'{i}', transform=ax.transAxes,
               fontsize=10, weight='bold', color='white',
               bbox=dict(boxstyle='round', facecolor='darkblue', alpha=0.7))
    
    # Mark the missing position with a question mark
    ax_missing = fig.add_subplot(gs[2, 2])
    ax_missing.text(0.5, 0.5, '?', fontsize=100, ha='center', va='center',
                    transform=ax_missing.transAxes, color='red', weight='bold')
    ax_missing.axis('on')
    ax_missing.set_xticks([])
    ax_missing.set_yticks([])
    # Add thick red border for missing cell
    for spine in ax_missing.spines.values():
        spine.set_edgecolor('red')
        spine.set_linewidth(5)
        spine.set_visible(True)
    
    # ========== SECTION 2: CANDIDATES (2 rows × 4 columns) ==========
    fig.text(0.65, 0.90, 'CANDIDATS (choisir parmi 8)', ha='center', fontsize=14,
             weight='bold', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.5))
    
    # Display candidates in 2 rows × 4 columns
    for i in range(8):
        row = i // 4  # 0 or 1
        col = i % 4   # 0, 1, 2, or 3

        ax = fig.add_subplot(gs[row, 3 + col])
        ax.imshow(images[8 + i], cmap='gray', vmin=0, vmax=255)
        ax.axis('on')
        ax.set_xticks([])
        ax.set_yticks([])

        # Highlight correct answer
        if show_answer and target is not None and i == target:
            # Add thick green border
            for spine in ax.spines.values():
                spine.set_edgecolor('green')
                spine.set_linewidth(6)
                spine.set_visible(True)
            # Add checkmark in corner
            ax.text(0.05, 0.95, f'✓ {i}', transform=ax.transAxes,
                   fontsize=12, weight='bold', color='white',
                   bbox=dict(boxstyle='round', facecolor='green', alpha=0.8))
        else:
            # Add gray border
            for spine in ax.spines.values():
                spine.set_edgecolor('gray')
                spine.set_linewidth(3)
                spine.set_visible(True)
            # Add candidate number in corner
            ax.text(0.05, 0.95, f'{i}', transform=ax.transAxes,
                   fontsize=10, weight='bold', color='white',
                   bbox=dict(boxstyle='round', facecolor='gray', alpha=0.7))
    
    # ========== SECTION 3: RULES (right side) ==========
    ax_rules = fig.add_subplot(gs[:, 7:])
    ax_rules.axis('off')
    
    # Title for rules section
    ax_rules.text(0.5, 0.95, '📋 RÈGLES APPLIQUÉES', ha='center', fontsize=16,
                 weight='bold', transform=ax_rules.transAxes,
                 bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    # Display rules
    y_pos = 0.85
    for attr_name in ATTRIBUTES:
        rule_type = rules[attr_name]
        explanation = explain_rule(rule_type)
        
        # Attribute name
        ax_rules.text(0.05, y_pos, f'• {attr_name}:', fontsize=12, weight='bold',
                     transform=ax_rules.transAxes, family='monospace')
        
        # Rule type
        ax_rules.text(0.05, y_pos - 0.05, f'  → {rule_type}', fontsize=11,
                     transform=ax_rules.transAxes, color='darkblue', family='monospace')
        
        # Explanation
        ax_rules.text(0.05, y_pos - 0.10, f'  {explanation}', fontsize=9,
                     transform=ax_rules.transAxes, color='gray', style='italic',
                     wrap=True)
        
        y_pos -= 0.18
    
    # Add overall title
    plt.suptitle(title, fontsize=18, weight='bold', y=0.96)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ Image saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='Visualize RAVEN matrices with rules')
    parser.add_argument('npz_file', type=str, help='Path to .npz file')
    parser.add_argument('--save', type=str, default=None, help='Save to file instead of showing')
    parser.add_argument('--no-answer', action='store_true', help='Hide the correct answer')
    
    args = parser.parse_args()
    
    # Load data
    npz_path = Path(args.npz_file)
    if not npz_path.exists():
        print(f"❌ Error: File not found: {npz_path}")
        return
    
    print(f"📂 Loading: {npz_path}")
    data = np.load(npz_path)
    
    images = data['image']
    target = data['target']
    meta_target = data['meta_target']
    
    print(f"📊 Image shape: {images.shape}")
    print(f"✅ Correct answer: {target}")
    print(f"📋 Rules: {meta_target[:5]}")  # First 5 are attribute rules
    
    # Show matrix with rules
    show_raven_with_rules(
        images, 
        target, 
        meta_target,
        title=f"RAVEN Matrix - {npz_path.name}",
        save_path=args.save,
        show_answer=not args.no_answer
    )

if __name__ == '__main__':
    main()

