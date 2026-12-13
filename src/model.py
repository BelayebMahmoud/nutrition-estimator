"""EfficientNet-B0 for transfer learning: frozen backbone, trainable last block(s) + new head."""

from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def build_model(num_classes: int, trainable_blocks: int = 1, pretrained: bool = True) -> nn.Module:
    """Load ImageNet weights, freeze early layers, replace the classifier for our classes.

    Early layers detect generic edges and textures that transfer well to food photos, so
    freezing them keeps those features and avoids overfitting ~250 images per class.
    """
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)
    for p in model.features.parameters():
        p.requires_grad = False
    # model.features is a sequence of 9 stages; the last ones hold the most task-specific features.
    for block in list(model.features)[-trainable_blocks:] if trainable_blocks > 0 else []:
        for p in block.parameters():
            p.requires_grad = True
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def set_train_mode(model: nn.Module, training: bool) -> None:
    """Like model.train(training), but frozen blocks always stay in eval mode.

    Freezing weights is not enough: in train mode, BatchNorm keeps updating its running
    statistics and stochastic depth randomly drops blocks. Keeping frozen blocks in eval mode
    makes them behave exactly as they will at inference time.
    """
    model.train(training)
    if training:
        for block in model.features:
            if not any(p.requires_grad for p in block.parameters()):
                block.eval()


def param_groups(model: nn.Module, lr_head: float, lr_last_block: float) -> list[dict]:
    """Two learning rates: the new head learns fast, the pretrained block is only nudged."""
    head = [p for p in model.classifier.parameters() if p.requires_grad]
    backbone = [p for p in model.features.parameters() if p.requires_grad]
    return [{"params": head, "lr": lr_head}, {"params": backbone, "lr": lr_last_block}]
