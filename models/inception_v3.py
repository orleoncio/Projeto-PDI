
from torchvision.models import inception_v3


def create_inception_v3(num_classes=6):
    return inception_v3(
        weights=None,
        num_classes=num_classes,
        aux_logits=False,
        init_weights=True
    )
