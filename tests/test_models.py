import math

import pytest
import torch

from ir_restore.models import UNet, build_model, count_parameters, time_embedding


def tiny_unet(in_channels=2):
    return UNet(in_channels=in_channels, base=8)


def randomise_output(model):
    torch.nn.init.normal_(model.out_conv.weight, std=0.1)


def test_output_shape():
    model = tiny_unet()
    out = model(torch.randn(3, 2, 32, 32), torch.rand(3))
    assert out.shape == (3, 1, 32, 32)


def test_parameter_count_is_in_the_stated_range():
    n = count_parameters(UNet(in_channels=2))
    assert 1_500_000 <= n <= 3_000_000


def test_one_input_channel_costs_one_filter_slice():
    # the first convolution has 9 * in_channels * 32 weights
    two = count_parameters(UNet(in_channels=2))
    one = count_parameters(UNet(in_channels=1))
    assert two - one == 9 * 32


def test_untrained_output_is_zero():
    out = tiny_unet()(torch.randn(2, 2, 32, 32), torch.rand(2))
    assert torch.count_nonzero(out) == 0


def test_time_input_changes_the_output():
    model = tiny_unet()
    randomise_output(model)
    x = torch.randn(1, 2, 32, 32)
    early = model(x, torch.tensor([0.1]))
    late = model(x, torch.tensor([0.9]))
    assert not torch.allclose(early, late)


def test_samples_in_a_batch_do_not_interact():
    model = tiny_unet()
    randomise_output(model)
    x = torch.randn(3, 2, 32, 32)
    t = torch.rand(3)
    together = model(x, t)[:1]
    alone = model(x[:1], t[:1])
    assert torch.allclose(together, alone, atol=1e-5)


def test_frame_sides_must_be_multiples_of_four():
    with pytest.raises(ValueError, match="multiples of 4"):
        tiny_unet()(torch.randn(1, 2, 30, 32), torch.rand(1))


def test_time_embedding_hand_values():
    zero = time_embedding(torch.tensor([0.0]), 4)
    assert zero.tolist() == [[0.0, 0.0, 1.0, 1.0]]
    # frequencies are 1 and 0.01, so t = 1 gives the angles 1000 and 10
    one = time_embedding(torch.tensor([1.0]), 4)
    expected = [math.sin(1000), math.sin(10), math.cos(1000), math.cos(10)]
    assert one[0].tolist() == pytest.approx(expected, abs=2e-4)


def test_build_model_picks_the_input_channels():
    assert build_model("regression", base=8).stem.in_channels == 1
    assert build_model("flow", base=8).stem.in_channels == 2
