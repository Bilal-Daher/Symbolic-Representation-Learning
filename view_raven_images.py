#!/usr/bin/env python3
"""
Simple script to visualize RAVEN-I matrices

Usage:
    python view_raven_images.py data/test-1k/center_single/RAVEN_0_train.npz
    python view_raven_images.py data/test-1k/center_single/RAVEN_0_train.npz --save output.png
"""

import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path


def show_raven_matrix(images, target=None, title="RAVEN Matrix", save_path=None):
    """
    Display RAVEN matrix with context (3x3 grid) and candidates (8 options)

    Args:
        images: (16, 160, 160) array - 8 context + 8 candidates
        target: index of correct answer (0-7), optional
        title: plot title
        save_path: if provided, save to this path instead of showing

    Structure:
        Context: 3x3 grid where position [2,2] (bottom-right) is missing
        - Row 1: images[0], images[1], images[2]
        - Row 2: images[3], images[4], images[5]
        - Row 3: images[6], images[7], [MISSING]
        Candidates: images[8] to images[15] (8 options)
    """
    # Create figure with two separate sections
    fig = plt.figure(figsize=(16, 8))

    # Create grid spec: left side for context (3x3), right side for candidates (2x4)
    gs = fig.add_gridspec(3, 8, hspace=0.3, wspace=0.3,
                          left=0.05, right=0.95, top=0.90, bottom=0.05)

    # ========== SECTION 1: CONTEXT (3x3 grid) ==========
    # Add section title
    fig.text(0.20, 0.95, 'CONTEXTE (3×3)', ha='center', fontsize=14,
             weight='bold', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

    # Display context: 3x3 grid
    context_positions = [
        (0, 0), (0, 1), (0, 2),  # Row 1
        (1, 0), (1, 1), (1, 2),  # Row 2
        (2, 0), (2, 1)           # Row 3 (only 2 images, 3rd is missing)
    ]

    for i, (row, col) in enumerate(context_positions):
        ax = fig.add_subplot(gs[row, col])
        ax.imshow(images[i], cmap='gray', vmin=0, vmax=255)
        ax.axis('off')
        # Add border
        for spine in ax.spines.values():
            spine.set_edgecolor('blue')
            spine.set_linewidth(2)
            spine.set_visible(True)

    # Mark the missing position with a question mark
    ax_missing = fig.add_subplot(gs[2, 2])
    ax_missing.text(0.5, 0.5, '?', fontsize=100, ha='center', va='center',
                    transform=ax_missing.transAxes, color='red', weight='bold')
    ax_missing.axis('off')
    # Add red border for missing cell
    for spine in ax_missing.spines.values():
        spine.set_edgecolor('red')
        spine.set_linewidth(4)
        spine.set_visible(True)

    # ========== SECTION 2: CANDIDATES (2 rows × 4 columns) ==========
    # Add section title
    fig.text(0.70, 0.95, 'CANDIDATS (choisir parmi 8)', ha='center', fontsize=14,
             weight='bold', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.5))

    # Display candidates in 2 rows × 4 columns
    for i in range(8):
        row = i // 4  # 0 or 1
        col = i % 4   # 0, 1, 2, or 3

        ax = fig.add_subplot(gs[row, 4 + col])
        ax.imshow(images[8 + i], cmap='gray', vmin=0, vmax=255)
        ax.axis('off')

        # Highlight correct answer
        if target is not None and i == target:
            # Add thick green border
            for spine in ax.spines.values():
                spine.set_edgecolor('green')
                spine.set_linewidth(5)
                spine.set_visible(True)
            # Add checkmark
            ax.text(0.5, -0.15, f'✓ RÉPONSE {i}', fontsize=12, ha='center',
                   transform=ax.transAxes, color='green', weight='bold')
        else:
            # Add thin gray border
            for spine in ax.spines.values():
                spine.set_edgecolor('gray')
                spine.set_linewidth(2)
                spine.set_visible(True)
            # Add candidate number
            ax.text(0.5, -0.15, f'{i}', fontsize=10, ha='center',
                   transform=ax.transAxes, color='black')

    # Add overall title
    plt.suptitle(title, fontsize=16, weight='bold', y=0.98)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ Image saved to: {save_path}")
    else:
        plt.show()

    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Visualize RAVEN-I matrices')
    parser.add_argument('file', type=str, help='Path to .npz file')
    parser.add_argument('--save', type=str, default=None, help='Save to file instead of displaying')
    parser.add_argument('--no-answer', action='store_true', help='Hide the correct answer')
    
    args = parser.parse_args()
    
    # Load data
    file_path = Path(args.file)
    if not file_path.exists():
        print(f"❌ Error: File not found: {file_path}")
        return
    
    print(f"📂 Loading: {file_path}")
    data = np.load(file_path)
    
    # Extract data
    images = data['image']
    target = None if args.no_answer else data['target']
    
    # Print info
    print(f"📊 Image shape: {images.shape}")
    if target is not None:
        print(f"✅ Correct answer: {target}")
    
    # Display
    title = f"RAVEN Matrix: {file_path.stem}"
    show_raven_matrix(images, target, title, args.save)
    
    if not args.save:
        print("\n💡 Tip: Use --save output.png to save the visualization")


if __name__ == '__main__':
    main()

