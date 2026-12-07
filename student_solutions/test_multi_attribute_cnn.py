
import argparse
import torch

from torch.utils.data import DataLoader

from utils.multi_attribute_dataset import MultiAttributeDataset
from models.multi_attribute_cnn_8x8 import MultiAttributeCNN8x8


parser = argparse.ArgumentParser()

parser.add_argument("--checkpoint", required=True)
parser.add_argument(
    "--data-dir",
    default="data/type_300_seed123"
)

args = parser.parse_args()

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Charger le nouveau jeu de test
dataset = MultiAttributeDataset(
    args.data_dir,
    split="test",
    image_size=160
)

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=False
)

# Charger le modèle déjà entraîné
model = MultiAttributeCNN8x8().to(device)

model.load_state_dict(
    torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=True
    )
)

model.eval()

attributes = ["type", "size", "color"]

correct = {attr: 0 for attr in attributes}
exact_correct = 0
total = 0

with torch.no_grad():

    for images, labels in loader:

        images = images.to(device)
        labels = {
            k: v.to(device)
            for k, v in labels.items()
        }

        outputs = model(images)

        exact_mask = torch.ones(
            images.size(0),
            dtype=torch.bool,
            device=device
        )

        for attr in attributes:

            predictions = outputs[attr].argmax(dim=1)

            is_correct = predictions == labels[attr]

            correct[attr] += is_correct.sum().item()
            exact_mask &= is_correct

        exact_correct += exact_mask.sum().item()
        total += images.size(0)


print("\nCheckpoint :", args.checkpoint)
print("Données :", args.data_dir)
print("Images :", total)

for attr in attributes:

    acc = 100 * correct[attr] / total

    print(
        f"{attr}: {acc:.2f}% "
        f"({correct[attr]}/{total})"
    )

exact_acc = 100 * exact_correct / total

print(
    f"\nExact Match: {exact_acc:.2f}% "
    f"({exact_correct}/{total})"
)
