import math

import pytest
import torch

from ir_restore.models import (
    UNet,
    build_model,
    count_parameters,
    euler_sample,
    flow_loss,
    flow_loss_from,
    interpolant,
    noise_from_seeds,
    regression_loss,
    restore_flow,
    restore_regression,
    time_embedding,
)


class Constant(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x, t):
        return torch.full_like(x[:, :1], self.value)


class Recorder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []
        self.times = []

    def forward(self, x, t):
        self.inputs.append(x.clone())
        self.times.append(t.clone())
        return torch.zeros_like(x[:, :1])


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


def test_interpolant_hand_example():
    x0 = torch.full((2, 1, 2, 2), 2.0)
    x1 = torch.full((2, 1, 2, 2), 6.0)
    x_t, velocity = interpolant(x0, x1, torch.tensor([0.25, 1.0]))
    # (1 - 0.25) * 2 + 0.25 * 6 = 3 and, at t = 1, the target itself
    assert x_t[0].unique().tolist() == [3.0]
    assert x_t[1].unique().tolist() == [6.0]
    assert velocity.unique().tolist() == [4.0]


def test_flow_loss_hand_value():
    degraded = torch.zeros(2, 1, 4, 4)
    clean = torch.ones(2, 1, 4, 4)
    x0 = torch.zeros(2, 1, 4, 4)
    loss = flow_loss_from(Constant(0.5), degraded, clean, x0, torch.tensor([0.3, 0.6]))
    # the target velocity is 1 - 0 = 1 and the model says 0.5
    assert loss.item() == pytest.approx(0.25)


def test_flow_loss_feeds_the_state_the_condition_and_the_time():
    model = Recorder()
    degraded = torch.full((1, 1, 4, 4), 0.7)
    clean = torch.ones(1, 1, 4, 4)
    flow_loss_from(
        model, degraded, clean, torch.zeros(1, 1, 4, 4), torch.tensor([0.25])
    )
    state = model.inputs[0]
    assert state.shape == (1, 2, 4, 4)
    assert state[:, 0].unique().tolist() == [0.25]
    assert state[:, 1].unique().tolist() == pytest.approx([0.7])
    assert model.times[0].tolist() == [0.25]


def test_flow_loss_draws_from_the_generator():
    model = tiny_unet()
    randomise_output(model)
    degraded, clean = torch.randn(2, 1, 16, 16), torch.randn(2, 1, 16, 16)
    first = flow_loss(model, degraded, clean, torch.Generator().manual_seed(1))
    again = flow_loss(model, degraded, clean, torch.Generator().manual_seed(1))
    other = flow_loss(model, degraded, clean, torch.Generator().manual_seed(2))
    assert first.item() == again.item()
    assert first.item() != other.item()


def test_regression_loss_hand_value():
    degraded = torch.full((2, 1, 4, 4), 0.2)
    clean = torch.full((2, 1, 4, 4), 0.5)
    loss = regression_loss(Constant(0.1), degraded, clean)
    # the output is 0.2 + 0.1 = 0.3 and the error to 0.5 is 0.2
    assert loss.item() == pytest.approx(0.2)


@pytest.mark.parametrize("steps", [1, 2, 4, 8])
def test_euler_with_an_oracle_field_reaches_the_target(steps):
    gen = torch.Generator().manual_seed(0)
    x0 = torch.randn((2, 1, 8, 8), generator=gen)
    x1 = torch.randn((2, 1, 8, 8), generator=gen)
    times = []

    def oracle(x, t):
        times.append(t[0].item())
        return (x1 - x) / (1 - t.view(-1, 1, 1, 1))

    out = euler_sample(oracle, x0, steps)
    assert torch.allclose(out, x1, atol=1e-4)
    assert times == pytest.approx([k / steps for k in range(steps)])


def test_noise_is_seeded_per_item_and_independent_of_the_batch():
    together = noise_from_seeds([5, 6, 7], (1, 8, 8))
    alone = noise_from_seeds([6], (1, 8, 8))
    assert together.shape == (3, 1, 8, 8)
    assert torch.equal(together[1], alone[0])
    assert not torch.equal(together[0], together[1])
    twin = noise_from_seeds([5, 5], (1, 8, 8))
    assert torch.equal(twin[0], twin[1])


def test_seeded_noise_is_standard_normal():
    noise = noise_from_seeds(range(64), (1, 32, 32))
    assert noise.mean().item() == pytest.approx(0.0, abs=0.01)
    assert noise.std().item() == pytest.approx(1.0, abs=0.02)


def test_regression_restores_the_input_before_training():
    degraded = torch.rand(2, 1, 16, 16) * 2 - 1
    out = restore_regression(tiny_unet(in_channels=1), degraded)
    assert torch.equal(out, degraded)


class ToCondition(torch.nn.Module):
    """Exact straight-path velocity towards the condition channel."""

    def forward(self, x, t):
        state, condition = x[:, :1], x[:, 1:2]
        return (condition - state) / (1 - t).view(-1, 1, 1, 1)


def test_the_sampler_feeds_the_state_then_the_condition_and_the_times():
    recorder = Recorder()
    degraded = torch.rand(2, 1, 16, 16) * 2 - 1
    restore_flow(recorder, degraded, [5, 6], steps=3)
    noise = noise_from_seeds([5, 6], (1, 16, 16))
    assert len(recorder.inputs) == 3
    for x, t, expected in zip(
        recorder.inputs, recorder.times, [0.0, 1 / 3, 2 / 3], strict=True
    ):
        # a zero velocity leaves the state at the noise
        assert torch.equal(x[:, :1], noise)
        assert torch.equal(x[:, 1:], degraded)
        assert torch.allclose(t, torch.full((2,), expected))


@pytest.mark.parametrize("steps", [1, 2, 4, 8])
def test_a_field_that_points_at_the_condition_restores_it_in_any_step_count(steps):
    degraded = torch.rand(2, 1, 16, 16) * 1.8 - 0.9
    restored = restore_flow(ToCondition(), degraded, [1, 2], steps)
    assert torch.allclose(restored, degraded, atol=1e-5)


def test_flow_restoration_is_seeded_and_in_range():
    model = tiny_unet()
    randomise_output(model)
    degraded = torch.rand(2, 1, 16, 16) * 2 - 1
    first = restore_flow(model, degraded, [1, 2], steps=2)
    again = restore_flow(model, degraded, [1, 2], steps=2)
    other = restore_flow(model, degraded, [3, 4], steps=2)
    assert first.shape == degraded.shape
    assert first.abs().max() <= 1
    assert torch.equal(first, again)
    assert not torch.allclose(first, other)
