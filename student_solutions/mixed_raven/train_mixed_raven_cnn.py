"""Entrainement sur 3 configurations : batch 32, <=50 epochs, early stopping.

Usage : python student_solutions/mixed_raven/train_mixed_raven_cnn.py --data-dir data/iraven_3x1000
"""
# Les scripts de ce dossier sont voisins de models/ et utils/.
# Ajouter student_solutions/ aux chemins d'import pour les executer directement.
import sys
from pathlib import Path

STUDENT_SOLUTIONS = Path(__file__).resolve().parents[1]
if str(STUDENT_SOLUTIONS) not in sys.path:
    sys.path.insert(0, str(STUDENT_SOLUTIONS))


import argparse
import csv
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.mixed_raven_cnn import MixedRavenCNN
from utils.mixed_raven_dataset import CONFIGS, MixedRavenDataset

NUM_CLASSES = {"presence": 2, "type": 5, "size": 6, "color": 10}


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = {
        k: {"loss_sum": 0., "n_images": 0, "correct_panels": 0,
            "presence_ok": 0, "presence_total": 0, "present_ok": 0,
            "present_total": 0, "type_ok": 0, "size_ok": 0, "color_ok": 0}
        for k in ("all", *CONFIGS)
    }

    for batch in loader:
        images = batch["image"].to(device)
        truth = {k: batch[k].to(device) for k in NUM_CLASSES}
        with torch.set_grad_enabled(training):
            outputs = model(images)
            losses = [criterion(outputs[k].reshape(-1, n), truth[k].reshape(-1))
                      for k, n in NUM_CLASSES.items()]
            loss = sum(losses)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        with torch.no_grad():
            pred = {k: outputs[k].argmax(dim=-1) for k in NUM_CLASSES}
            present = truth["presence"] == 1
            presence_correct = pred["presence"] == truth["presence"]
            panel_correct = presence_correct.clone()
            for k in ("type", "size", "color"):
                panel_correct &= (~present | (pred[k] == truth[k]))
            exact = panel_correct.all(dim=1)

            cfgids = batch["config_id"].to(device)
            for name in ("all", *CONFIGS):
                mask = torch.ones(images.shape[0], dtype=torch.bool, device=device) if name == "all" else (cfgids == CONFIGS.index(name))
                n = int(mask.sum().item())
                if n == 0:
                    continue
                v = totals[name]
                v["loss_sum"] += float(loss.item()) * n
                v["n_images"] += n
                v["correct_panels"] += int(exact[mask].sum().item())
                v["presence_ok"] += int(presence_correct[mask].sum().item())
                v["presence_total"] += n * 9
                occupied = present[mask]
                v["present_total"] += int(occupied.sum().item())
                for k in ("type", "size", "color"):
                    v[k + "_ok"] += int(((pred[k][mask] == truth[k][mask]) & occupied).sum().item())

    results = {}
    for key, v in totals.items():
        n = v["n_images"]
        if not n:
            continue
        result = {"loss": v["loss_sum"] / n, "exact": 100 * v["correct_panels"] / n,
                  "presence": 100 * v["presence_ok"] / v["presence_total"]}
        for k in ("type", "size", "color"):
            result[k] = 100 * v[k + "_ok"] / max(1, v["present_total"])
        results[key] = result
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/iraven_3x1000")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-puzzles-per-config", type=int, default=0,
                        help="0=dataset entier; utiliser 5-10 pour un smoke test")
    parser.add_argument("--checkpoint", default="outputs/mixed_raven_3x1000_best.pt")
    parser.add_argument("--history", default="outputs/mixed_raven_3x1000_history.csv")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("epochs, batch-size et patience doivent etre > 0")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA indisponible sur cet environnement")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    limit = args.max_puzzles_per_config or None
    train = MixedRavenDataset(args.data_dir, "train", max_puzzles_per_config=limit)
    val = MixedRavenDataset(args.data_dir, "val", max_puzzles_per_config=limit)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers)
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
    print("5 convolutions, 9 slots, ReLU; Softmax seulement a l'inference")

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        val_metrics = run_epoch(model, val_loader, criterion, device)
        tl = train_metrics["all"]["loss"]
        vl = val_metrics["all"]["loss"]
        ex = val_metrics["all"]["exact"]
        improved = vl < best_val_loss - args.min_delta
        if improved:
            best_val_loss = vl
            epochs_without_improvement = 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                        "val_loss": vl, "configurations": list(CONFIGS),
                        "seed": args.seed, "architecture": "MixedRavenCNN-5conv-9slots"}, checkpoint)
        else:
            epochs_without_improvement += 1

        history.append({"epoch": epoch, "train_loss": tl, "val_loss": vl,
                        "val_exact": ex,
                        **{f"val_exact_{c}": val_metrics[c]["exact"] for c in CONFIGS}})
        with history_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)
        print(f"Epoch {epoch:02d}/{args.epochs} : train_loss={tl:.4f} | val_loss={vl:.4f} | val_exact={ex:.2f}% | best={'oui' if improved else 'non'}")
        print("  Val par configuration : " + " | ".join(f"{c}={val_metrics[c]['exact']:.2f}%" for c in CONFIGS))
        if epochs_without_improvement >= args.patience:
            print(f"Early stopping : {args.patience} epoques sans amelioration de val_loss.")
            break

    print(f"Meilleur checkpoint : {checkpoint} | min validation loss : {best_val_loss:.4f}")
    print(f"Historique CSV : {history_path}")


if __name__ == "__main__":
    main()