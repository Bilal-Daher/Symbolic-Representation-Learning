"""Etude de l'effet du nombre de puzzles d'entrainement, a CNN fixe.

Organisation attendue :
    student_solutions/mixed_raven/train_data_ablation.py
    student_solutions/mixed_raven/train_mixed_raven_cnn.py
    student_solutions/models/mixed_raven_cnn.py
    student_solutions/utils/mixed_raven_dataset.py

Exemple :
    python student_solutions/mixed_raven/train_data_ablation.py \
        --data-dir data/iraven_3x1000 --train-puzzles-per-config 180 \
        --epochs 50 --batch-size 32 --patience 7 \
        --checkpoint outputs/mixed_raven_5conv_180_best.pt \
        --history outputs/mixed_raven_5conv_180_history.csv

Le jeu de validation est TOUJOURS complet. Test reserve a l'evaluation finale.
"""

import argparse
import csv
import random
import sys
from pathlib import Path

STUDENT_SOLUTIONS = Path(__file__).resolve().parents[1]
if str(STUDENT_SOLUTIONS) not in sys.path:
    sys.path.insert(0, str(STUDENT_SOLUTIONS))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from models.mixed_raven_cnn import MixedRavenCNN
from utils.mixed_raven_dataset import CONFIGS, MixedRavenDataset
from train_mixed_raven_cnn import run_epoch


def select_training_panels(dataset, puzzles_per_config, seed):
    """Tire N puzzles, pas N images ; conserve les 16 panels de chaque puzzle."""
    picked = []
    rng = random.Random(seed)
    for config in CONFIGS:
        indices = [
            i for i, (_path, puzzle_config) in enumerate(dataset.puzzles)
            if puzzle_config == config
        ]
        if puzzles_per_config > len(indices):
            raise ValueError(
                f"{config}: demande {puzzles_per_config}, disponibles {len(indices)} puzzles train"
            )
        selected = sorted(rng.sample(indices, puzzles_per_config))
        for puzzle_index in selected:
            picked.extend(range(puzzle_index * 16, (puzzle_index + 1) * 16))
        print(
            f"{config}: {len(selected)} puzzles d'entrainement "
            f"= {len(selected) * 16} images"
        )
    return picked


def main():
    print("[1/5] Script demarre : preparation des arguments...", flush=True)
    parser = argparse.ArgumentParser(description="Ablation donnees : meme CNN, meme val/test")
    parser.add_argument("--data-dir", default="data/iraven_3x1000")
    parser.add_argument("--train-puzzles-per-config", type=int, default=180)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--checkpoint", default="outputs/mixed_raven_5conv_180_best.pt")
    parser.add_argument("--history", default="outputs/mixed_raven_5conv_180_history.csv")
    args = parser.parse_args()

    if args.train_puzzles_per_config < 1:
        parser.error("--train-puzzles-per-config doit etre > 0")
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("epochs, batch-size, patience doivent etre > 0")
    if args.min_delta < 0:
        parser.error("min-delta doit etre >= 0")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA indisponible sur cet environnement")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # IMPORTANT : la taille reduite ne concerne QUE le train.
    print("[2/5] Chargement des annotations du TRAIN complet...", flush=True)
    full_train = MixedRavenDataset(args.data_dir, "train")
    print(f"[2/5] TRAIN charge : {len(full_train.puzzles)} puzzles.", flush=True)
    selected_panel_indices = select_training_panels(
        full_train, args.train_puzzles_per_config, args.seed
    )
    train = Subset(full_train, selected_panel_indices)
    print("[3/5] Chargement de la VALIDATION complete...", flush=True)
    val = MixedRavenDataset(args.data_dir, "val")
    print(f"[3/5] VALIDATION chargee : {len(val) // 16} puzzles.", flush=True)

    print(f"Train reduit : {len(train)} images")
    print(f"Validation COMPLETE : {len(val)} images ({len(val) // 16} puzzles)")
    print("Test : jamais utilise pendant l'entrainement")

    train_loader = DataLoader(
        train, batch_size=args.batch_size, shuffle=True, num_workers=args.workers
    )
    val_loader = DataLoader(
        val, batch_size=args.batch_size, shuffle=False, num_workers=args.workers
    )

    model = MixedRavenCNN().to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    checkpoint = Path(args.checkpoint)
    history_path = Path(args.history)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    history = []

    print(f"Device={device} | train={len(train)} images | val={len(val)} images")
    print("Parametres entrainables :", sum(p.numel() for p in model.parameters()))
    print("CNN inchange : 5 convolutions, 9 slots, ReLU; Softmax a l'inference")
    print("Checkpoint :", checkpoint)

    print("[4/5] Entrainement commence (une epoque peut durer sur CPU)...", flush=True)
    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch:02d}/{args.epochs} : debut train + validation...", flush=True)
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        val_metrics = run_epoch(model, val_loader, criterion, device)
        tl = train_metrics["all"]["loss"]
        vl = val_metrics["all"]["loss"]
        ex = val_metrics["all"]["exact"]
        improved = vl < best_val_loss - args.min_delta

        if improved:
            best_val_loss = vl
            epochs_without_improvement = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_loss": vl,
                "configurations": list(CONFIGS),
                "seed": args.seed,
                "architecture": "MixedRavenCNN-5conv-9slots",
                "train_puzzles_per_config": args.train_puzzles_per_config,
            }, checkpoint)
        else:
            epochs_without_improvement += 1

        history.append({
            "epoch": epoch, "train_loss": tl, "val_loss": vl,
            "val_exact": ex,
            **{f"val_exact_{c}": val_metrics[c]["exact"] for c in CONFIGS},
        })
        with history_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)

        print(
            f"Epoch {epoch:02d}/{args.epochs} : "
            f"train_loss={tl:.4f} | val_loss={vl:.4f} | "
            f"val_exact={ex:.2f}% | best={'oui' if improved else 'non'}",
            flush=True,
        )
        print("  Val par configuration : " + " | ".join(
            f"{c}={val_metrics[c]['exact']:.2f}%" for c in CONFIGS
        ), flush=True)
        if epochs_without_improvement >= args.patience:
            print(f"Early stopping : {args.patience} epoques sans amelioration.")
            break

    print("[5/5] Entrainement termine.", flush=True)
    print(f"Meilleur checkpoint : {checkpoint} | min validation loss : {best_val_loss:.4f}")
    print(f"Historique CSV : {history_path}")


if __name__ == "__main__":
    main()
