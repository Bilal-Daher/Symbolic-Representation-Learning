
import torch
import torch.nn as nn

try:
    from .multi_attribute_cnn import MultiAttributeCNN
except ImportError:
    from multi_attribute_cnn import MultiAttributeCNN


class MultiAttributeCNN8x8(MultiAttributeCNN):

    def __init__(self):
        super().__init__()

        # Conserver une représentation spatiale 8x8
        self.features[-1] = nn.AdaptiveAvgPool2d((8, 8))

        # Adapter la couche partagée
        self.shared[1] = nn.Linear(64 * 8 * 8, 64)


if __name__ == "__main__":

    model = MultiAttributeCNN8x8()

    x = torch.randn(2, 1, 160, 160)

    outputs = model(x)

    for name, output in outputs.items():
        print(f"{name} :", output.shape)

    print(
        "Nombre de paramètres :",
        sum(p.numel() for p in model.parameters())
    )

    criterion = nn.CrossEntropyLoss()

    labels = {
        "type": torch.tensor([0, 3]),
        "size": torch.tensor([4, 2]),
        "color": torch.tensor([2, 7])
    }

    loss = sum(
        criterion(outputs[attr], labels[attr])
        for attr in labels
    )

    loss.backward()
    print("Backward : OK")
