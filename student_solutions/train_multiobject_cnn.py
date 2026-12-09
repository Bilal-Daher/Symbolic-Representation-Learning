
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.multiobject_cnn import MultiObjectCNN
from utils.multiobject_dataset import MultiObjectDataset


NUM_CLASSES = {
    "presence": 2,
    "type": 5,
    "size": 6,
    "color": 10,
}


def run_epoch(model, loader, criterion, optimizer=None):

    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_images = 0
    correct_presence = 0
    correct_attributes = {
        "type": 0,
        "size": 0,
        "color": 0,
    }

    total_objects = 0
    exact_panels = 0

    for batch in loader:

        images = batch["image"]

        labels = {
            "presence": batch["presence"].long(),
            "type": batch["type"],
            "size": batch["size"],
            "color": batch["color"],
        }

        with torch.set_grad_enabled(training):

            outputs = model(images)

            losses = {}

            for attr, classes in NUM_CLASSES.items():

                losses[attr] = criterion(
                    outputs[attr].reshape(-1, classes),
                    labels[attr].reshape(-1),
                )

            loss = sum(losses.values())

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        batch_size = images.shape[0]
        total_images += batch_size
        total_loss += loss.item() * batch_size

        with torch.no_grad():

            predictions = {
                attr: outputs[attr].argmax(dim=-1)
                for attr in NUM_CLASSES
            }

            present = labels["presence"].bool()

            correct_presence += (
                predictions["presence"] == labels["presence"]
            ).sum().item()

            total_objects += present.sum().item()

            # Un slot est correct si sa présence est correcte
            slot_correct = (
                predictions["presence"] == labels["presence"]
            )

            for attr in ("type", "size", "color"):

                correct = predictions[attr] == labels[attr]

                correct_attributes[attr] += (
                    correct & present
                ).sum().item()

                # Les attributs des slots vides sont ignorés
                slot_correct &= (~present | correct)

            # Une image est entièrement correcte lorsque
            # tous ses slots et attributs sont corrects
            exact_panels += slot_correct.all(dim=1).sum().item()

    metrics = {
        "loss": total_loss / total_images,
        "presence": (
            100 * correct_presence / (total_images * 4)
        ),
        "exact": 100 * exact_panels / total_images,
    }

    for attr in ("type", "size", "color"):
        metrics[attr] = (
            100 * correct_attributes[attr] / total_objects
            if total_objects else 0.0
        )

    return metrics


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        default="data/distribute_four_pilot",
    )

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)

    args = parser.parse_args()

    torch.manual_seed(42)

    train_data = MultiObjectDataset(
        data_dir=args.data_dir,
        split="train",
    )

    val_data = MultiObjectDataset(
        data_dir=args.data_dir,
        split="val",
    )

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = MultiObjectCNN()

    criterion = nn.CrossEntropyLoss(
        ignore_index=-100
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    checkpoint = Path(
        "outputs/multiobject_cnn_aligned_300_best.pt"
    )

    checkpoint.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_loss = float("inf")

    print("=== ENTRAINEMENT MULTI-OBJETS ===")
    print("Train :", len(train_data), "images")
    print("Validation :", len(val_data), "images")
    print(
        "Parametres :",
        sum(p.numel() for p in model.parameters())
    )

    for epoch in range(1, args.epochs + 1):

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
        )

        if val_metrics["loss"] < best_loss:

            best_loss = val_metrics["loss"]

            torch.save(
                model.state_dict(),
                checkpoint,
            )

        print(f"\nEpoch {epoch}/{args.epochs}")

        print(
            f"Train Loss : {train_metrics['loss']:.4f}"
        )

        print(
            f"Val Loss   : {val_metrics['loss']:.4f}"
        )

        for attr in ("presence", "type", "size", "color"):

            print(
                f"Val {attr}: "
                f"{val_metrics[attr]:.2f}%"
            )

        print(
            f"Val Panel Exact Match : "
            f"{val_metrics['exact']:.2f}%"
        )

    print("\nCheckpoint :", checkpoint)


if __name__ == "__main__":
    main()
