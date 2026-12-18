import numpy as np
import pytest
import torch

import ir_restore.train as train_module
from ir_restore.models import UNet
from ir_restore.train import cosine_factor, default_device, make_batch, train


def toy_frames(n=8, size=32, seed=0):
    rng = np.random.default_rng(seed)
    small = torch.from_numpy(rng.random((n, 1, 5, 5)).astype(np.float32))
    big = torch.nn.functional.interpolate(small, size=(size, size), mode="bicubic")
    return (big[:, 0].clamp(0, 1) * 255).round().to(torch.uint8)


def test_batch_shape_dtype_and_values():
    frames = toy_frames()
    batch = make_batch(frames, torch.Generator().manual_seed(0), batch_size=5, crop=16)
    assert batch.shape == (5, 1, 16, 16)
    assert batch.dtype == torch.float32
    assert torch.allclose(batch * 255, (batch * 255).round(), atol=1e-3)
    assert batch.min() >= 0 and batch.max() <= 1


def test_crops_are_windows_of_the_frame_and_cover_every_position():
    columns = torch.arange(32).repeat(32, 1).to(torch.uint8)[None]
    gen = torch.Generator().manual_seed(1)
    batch = (make_batch(columns, gen, batch_size=400, crop=24) * 255).round()
    first, last = batch[:, 0, 0, 0], batch[:, 0, 0, -1]
    # a plain crop counts up from its left offset, a mirrored one counts down to it
    lefts = torch.minimum(first, last)
    assert sorted(lefts.unique().tolist()) == list(range(9))
    plain = first < last
    assert 150 <= plain.sum().item() <= 250
    assert torch.equal(batch[plain][:, 0, 0, :], lefts[plain, None] + torch.arange(24))


def test_crop_rows_stay_inside_the_frame():
    rows = torch.arange(32).view(-1, 1).repeat(1, 32).to(torch.uint8)[None]
    gen = torch.Generator().manual_seed(2)
    batch = (make_batch(rows, gen, batch_size=300, crop=24) * 255).round()
    tops = batch[:, 0, 0, 0]
    assert sorted(tops.unique().tolist()) == list(range(9))
    assert torch.equal(batch[:, 0, :, 5], tops[:, None] + torch.arange(24))


def test_crop_larger_than_the_frame_is_refused():
    with pytest.raises(ValueError, match="larger"):
        make_batch(toy_frames(size=16), torch.Generator(), batch_size=2, crop=32)


def test_cosine_factor_hand_values():
    assert cosine_factor(0, 100) == pytest.approx(1.0)
    assert cosine_factor(50, 100) == pytest.approx(0.55)
    assert cosine_factor(100, 100) == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("kind", "channels", "ratio"), [("regression", 1, 0.9), ("flow", 2, 0.8)]
)
def test_training_lowers_the_loss(kind, channels, ratio):
    model = UNet(in_channels=channels, base=16)
    _, losses = train(
        kind, toy_frames(), steps=80, batch_size=8, crop=32, lr=1e-3, model=model
    )
    assert len(losses) == 80
    assert np.mean(losses[-10:]) < ratio * np.mean(losses[:10])


def test_same_seed_gives_the_same_weights():
    def run(seed):
        torch.manual_seed(seed)
        model = UNet(in_channels=1, base=8)
        trained, losses = train(
            "regression",
            toy_frames(),
            steps=4,
            batch_size=4,
            crop=16,
            seed=seed,
            model=model,
        )
        return trained, losses

    first, first_losses = run(0)
    again, again_losses = run(0)
    other, _ = run(1)
    assert first_losses == again_losses
    for a, b in zip(first.parameters(), again.parameters(), strict=True):
        assert torch.allclose(a, b, atol=1e-6)
    assert any(
        not torch.allclose(a, b)
        for a, b in zip(first.parameters(), other.parameters(), strict=True)
    )


def test_both_kinds_train_on_the_same_crops_and_degradations(monkeypatch):
    seen = {"regression": [], "flow": []}

    def recording(kind, real):
        def spy(model, degraded, clean, *rest):
            seen[kind].append((degraded.clone(), clean.clone()))
            return real(model, degraded, clean, *rest)

        return spy

    monkeypatch.setattr(
        "ir_restore.train.regression_loss",
        recording("regression", train_module.regression_loss),
    )
    monkeypatch.setattr(
        "ir_restore.train.flow_loss", recording("flow", train_module.flow_loss)
    )
    for kind, channels in (("regression", 1), ("flow", 2)):
        train(
            kind,
            toy_frames(),
            steps=5,
            batch_size=4,
            crop=16,
            seed=3,
            model=UNet(in_channels=channels, base=8),
        )
    assert len(seen["regression"]) == len(seen["flow"]) == 5
    for (deg_a, clean_a), (deg_b, clean_b) in zip(
        seen["regression"], seen["flow"], strict=True
    ):
        assert torch.equal(deg_a, deg_b) and torch.equal(clean_a, clean_b)
    # the batches are not the same at every step
    assert not torch.equal(seen["flow"][0][1], seen["flow"][1][1])


def test_a_loss_that_is_not_finite_stops_the_run():
    model = UNet(in_channels=1, base=8)
    with torch.no_grad():
        model.out_conv.weight.fill_(float("nan"))
    with pytest.raises(RuntimeError, match="NaN or infinite"):
        train("regression", toy_frames(), steps=2, batch_size=2, crop=16, model=model)


def test_training_returns_a_model_in_eval_mode():
    model = UNet(in_channels=1, base=8)
    trained, _ = train(
        "regression", toy_frames(), steps=1, batch_size=2, crop=16, model=model
    )
    assert not trained.training


def test_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="kind"):
        train("diffusion", toy_frames(), steps=1)


@pytest.mark.parametrize("available", [True, False])
def test_the_default_device_follows_cuda(monkeypatch, available):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    assert default_device() == ("cuda" if available else "cpu")
