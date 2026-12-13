import torch

from src.model import build_model, param_groups, set_train_mode


def test_output_has_one_logit_per_class() -> None:
    model = build_model(num_classes=5, trainable_blocks=1, pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, 224, 224)).shape == (2, 5)


def test_only_last_block_and_head_are_trainable() -> None:
    model = build_model(num_classes=5, trainable_blocks=1, pretrained=False)
    blocks = list(model.features)
    assert all(not p.requires_grad for b in blocks[:-1] for p in b.parameters())
    assert all(p.requires_grad for p in blocks[-1].parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())


def test_configured_trainable_blocks(cfg) -> None:
    n = cfg["model"]["trainable_blocks"]
    model = build_model(num_classes=5, trainable_blocks=n, pretrained=False)
    blocks = list(model.features)
    assert all(not p.requires_grad for b in blocks[:-n] for p in b.parameters())
    assert all(p.requires_grad for b in blocks[-n:] for p in b.parameters())


def test_frozen_blocks_stay_in_eval_mode_while_training() -> None:
    model = build_model(num_classes=5, trainable_blocks=2, pretrained=False)
    set_train_mode(model, True)
    blocks = list(model.features)
    assert all(not b.training for b in blocks[:-2])  # frozen BatchNorm stats don't drift
    assert all(b.training for b in blocks[-2:])
    assert model.classifier.training
    set_train_mode(model, False)
    assert not any(m.training for m in model.modules())


def test_param_groups_use_two_learning_rates() -> None:
    model = build_model(num_classes=5, trainable_blocks=1, pretrained=False)
    groups = param_groups(model, lr_head=1e-3, lr_last_block=1e-4)
    assert [g["lr"] for g in groups] == [1e-3, 1e-4]
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == sum(p.numel() for g in groups for p in g["params"])
