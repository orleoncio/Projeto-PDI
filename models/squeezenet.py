import torch.nn as nn
from torchvision.models import (
    SqueezeNet1_0_Weights,
    SqueezeNet1_1_Weights,
    squeezenet1_0,
    squeezenet1_1,
)


def create_squeezenet(num_classes=6, version="1.0", pretrained=False):
    """Cria a SqueezeNet 1.0/1.1 com ou sem pesos ImageNet."""
    builders = {
        "1.0": (squeezenet1_0, SqueezeNet1_0_Weights.DEFAULT),
        "1.1": (squeezenet1_1, SqueezeNet1_1_Weights.DEFAULT),
    }
    try:
        builder, weights = builders[version]
    except KeyError as exc:
        raise ValueError(f"Versão SqueezeNet inválida: {version}. Use '1.0' ou '1.1'.") from exc

    if pretrained:
        model = builder(weights=weights)
        original_classifier = model.classifier[1]
        classifier = nn.Conv2d(
            in_channels=original_classifier.in_channels,
            out_channels=num_classes,
            kernel_size=original_classifier.kernel_size,
            stride=original_classifier.stride,
            padding=original_classifier.padding,
        )
        nn.init.normal_(classifier.weight, mean=0.0, std=0.01)
        if classifier.bias is not None:
            nn.init.constant_(classifier.bias, 0.0)
        model.classifier[1] = classifier
        model.num_classes = num_classes
        return model

    return builder(weights=None, num_classes=num_classes)
