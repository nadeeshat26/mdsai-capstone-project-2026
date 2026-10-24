"""Transfer-learning classifiers with a single "non-empty" logit.

- ``mobilenet_v3_small``: ImageNet weights (IMAGENET1K_V1). The pretrained classifier
  (576 -> 1024, Hardswish, Dropout) is kept and only its last layer is replaced by
  ``Linear(1024, 1)``. Head = ``model.classifier``.
- ``resnet50``: ImageNet weights (IMAGENET1K_V2); ``fc`` replaced by ``Linear(2048, 1)``.
  Head = ``model.fc``.

``freeze_backbone=True`` (feature extraction) turns off gradients for everything except the
head; :func:`set_train_mode` then also keeps the backbone's BatchNorm layers in eval mode so
their ImageNet statistics are not updated.
"""

from __future__ import annotations

from torch import nn

ARCHS = ("mobilenet_v3_small", "resnet50")


def head_of(model: nn.Module) -> nn.Module:
    """The trainable head module (classifier for MobileNetV3, fc for ResNet)."""
    if hasattr(model, "classifier"):
        return model.classifier
    if hasattr(model, "fc"):
        return model.fc
    raise ValueError(f"unknown model type {type(model).__name__}")


def build_model(arch: str, pretrained: bool = True, freeze_backbone: bool = False) -> nn.Module:
    """Build ``arch`` with a single-logit head; optionally freeze the backbone."""
    from torchvision import models

    if arch == "mobilenet_v3_small":
        w = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v3_small(weights=w)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    elif arch == "resnet50":
        w = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=w)
        model.fc = nn.Linear(model.fc.in_features, 1)
    else:
        raise ValueError(f"arch must be one of {ARCHS}, got {arch!r}")
    if freeze_backbone:
        head = {id(p) for p in head_of(model).parameters()}
        for p in model.parameters():
            p.requires_grad = id(p) in head
    return model


def set_train_mode(model: nn.Module, freeze_backbone: bool) -> None:
    """``model.train()``, but with a frozen backbone in eval mode (fixed BatchNorm stats)."""
    if freeze_backbone:
        model.eval()
        head_of(model).train()
    else:
        model.train()


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Total and trainable parameter counts."""
    return {
        "total": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
