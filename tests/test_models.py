import pytest
import torch

from classifier.models import MODEL_REGISTRY, build_model


@pytest.mark.parametrize("name", sorted(MODEL_REGISTRY))
@pytest.mark.parametrize("size", [64, 96])
def test_forward_shape(name, size):
    kwargs = {"pretrained": False} if name == "resnet18" else {}
    model = build_model(name, num_classes=3, **kwargs).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, size, size))
    assert out.shape == (2, 3)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("name", sorted(MODEL_REGISTRY))
def test_backward_updates_all_trainable_params(name):
    kwargs = {"pretrained": False} if name == "resnet18" else {}
    model = build_model(name, num_classes=2, **kwargs).train()
    loss = torch.nn.functional.cross_entropy(model(torch.randn(4, 3, 64, 64)), torch.tensor([0, 1, 0, 1]))
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing


def test_freeze_backbone_only_trains_head():
    model = build_model("resnet18", num_classes=2, pretrained=False, freeze_backbone=True)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(n.startswith("backbone.fc.") for n in trainable)


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        build_model("nope", num_classes=2)
