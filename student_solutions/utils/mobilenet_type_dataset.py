
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

try:
    from .type_dataset import TypeDataset
except ImportError:
    from type_dataset import TypeDataset


class MobileNetTypeDataset(TypeDataset):

    def __init__(self, data_dir, split, image_size=160):

        super().__init__(
            data_dir=data_dir,
            split=split,
            image_size=image_size
        )

        # Normalisation utilisée par les poids ImageNet
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    def __getitem__(self, index):

        # Image initiale : [1, 160, 160]
        image, label = super().__getitem__(index)

        # Répéter le canal gris trois fois
        # Nouvelle forme : [3, 160, 160]
        image = image.repeat(3, 1, 1)

        # Normaliser les trois canaux
        image = self.normalize(image)

        return image, label


if __name__ == "__main__":

    dataset = MobileNetTypeDataset(
        "data/type_300",
        "train"
    )

    image, label = dataset[0]

    print("Nombre d'images :", len(dataset))
    print("Image :", image.shape)
    print("Label :", label.item())

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True
    )

    images, labels = next(iter(loader))

    print("Batch images :", images.shape)
    print("Batch labels :", labels.shape)
