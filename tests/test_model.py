import torch

from transparent_obstacle_perception.models.mobile_trans_segnet import MobileTransSegNet


def test_mobile_trans_segnet_output_shapes() -> None:
    model = MobileTransSegNet(num_classes=1, pretrained_backbone=False)
    x = torch.randn(2, 3, 256, 256)
    out = model(x)
    assert "logits" in out and "edge" in out
    assert tuple(out["logits"].shape) == (2, 1, 256, 256)
    assert tuple(out["edge"].shape) == (2, 1, 256, 256)
