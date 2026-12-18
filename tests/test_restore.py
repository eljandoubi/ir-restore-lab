import torch

from ir_restore.models import UNet
from ir_restore.restore import (
    flow_restorer,
    identity_restorer,
    restore_frames,
    unet_restorer,
)


def frames(n=5, size=16, seed=0):
    return torch.rand((n, 1, size, size), generator=torch.Generator().manual_seed(seed))


def trained_looking(in_channels):
    torch.manual_seed(0)
    model = UNet(in_channels=in_channels, base=8)
    torch.nn.init.normal_(model.out_conv.weight, std=0.1)
    return model


def test_seeds_follow_their_items_across_batches():
    def add_seed(degraded, seeds):
        return degraded + torch.tensor(seeds, dtype=degraded.dtype).view(-1, 1, 1, 1)

    x = frames()
    out = restore_frames(add_seed, x, [10, 20, 30, 40, 50], batch_size=2)
    expected = x + torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0]).view(-1, 1, 1, 1)
    assert torch.equal(out, expected)


def test_identity_restorer_returns_the_input():
    x = frames()
    out = restore_frames(identity_restorer(), x, list(range(5)), batch_size=3)
    assert torch.equal(out, x)


def test_untrained_regression_restorer_returns_the_input():
    model = UNet(in_channels=1, base=8)
    x = frames()
    out = restore_frames(unet_restorer(model), x, [0] * 5)
    assert torch.allclose(out, x, atol=1e-6)
    assert not model.training


def test_regression_restorer_output_is_a_frame_batch_in_range():
    x = frames()
    out = restore_frames(unet_restorer(trained_looking(1)), x, [0] * 5)
    assert out.shape == x.shape
    assert out.min() >= 0 and out.max() <= 1
    assert not torch.allclose(out, x)


def test_flow_restorer_is_deterministic_and_seed_dependent():
    restorer = flow_restorer(trained_looking(2), steps=2)
    x = frames(n=3)
    first = restore_frames(restorer, x, [1, 2, 3])
    again = restore_frames(restorer, x, [1, 2, 3])
    other = restore_frames(restorer, x, [4, 5, 6])
    assert torch.equal(first, again)
    assert not torch.allclose(first, other)
    assert first.min() >= 0 and first.max() <= 1


def test_flow_restorer_does_not_depend_on_the_batch_size():
    restorer = flow_restorer(trained_looking(2), steps=2)
    x = frames(n=4)
    single = restore_frames(restorer, x, [1, 2, 3, 4], batch_size=1)
    together = restore_frames(restorer, x, [1, 2, 3, 4], batch_size=4)
    assert torch.allclose(single, together, atol=1e-5)


def test_the_number_of_steps_changes_the_flow_output():
    model = trained_looking(2)
    x = frames(n=2)
    one = restore_frames(flow_restorer(model, steps=1), x, [1, 2])
    four = restore_frames(flow_restorer(model, steps=4), x, [1, 2])
    assert not torch.allclose(one, four)
