import io

import numpy as np
import pytest
import torch


def test_parameter_counts_and_history_masks(scientific):
    ag, qb, qs = scientific
    assert sum(p.numel() for p in ag.Learner("guided", "value").parameters()) == 11331
    assert sum(p.numel() for p in ag.Learner("fixed", "value").parameters()) == 11464
    for budget in qb.BUDGETS:
        assert sum(p.numel() for p in qb.BudgetLearner("guided", budget).parameters()) == 13666
        assert sum(p.numel() for p in qb.BudgetLearner("grid", budget).parameters()) == 13753
    for budget in [3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 26]:
        assert sum(p.numel() for p in qs.ScalingLearner(budget, 26).parameters()) == 17122
    context = torch.tensor([[[0.0, 0.2], [0.25, 0.3]]])
    features = qb.BudgetLearner.features(context)
    assert features.shape == (1, 42)
    torch.testing.assert_close(features[0, :4], torch.tensor([-1, -0.6, -0.5, -0.4]), rtol=0, atol=6e-8)
    assert torch.count_nonzero(features[0, 4:28]) == 0
    assert features[0, 28:30].tolist() == [1, 1]
    assert torch.count_nonzero(features[0, 30:]) == 0


def test_counted_unclipped_responses_and_repetition(scientific):
    ag, qb, _ = scientific
    latent = torch.tensor([[0.5, 0.5, 1.0]])
    task = ag.Tasks("value_linear", latent)
    access = qb.NoisyAccess(task, torch.tensor([[2.0, -2.0, 0.0, 0.0]]))
    model = qb.RepeatLearner(qb.BudgetLearner("guided", 3), (2, 1, 1))
    context = model.collect(access, 1)
    locations, responses = access.trace()
    assert task.calls == 4 and locations.shape == (1, 4)
    assert responses[0, 0] > 1 and responses[0, 1] < 0
    torch.testing.assert_close(context[:, 0, 1], responses[:, :2].mean(1), atol=0, rtol=0)
    assert locations[0, 0] == locations[0, 1] == 0
    with pytest.raises(AssertionError):
        access(torch.tensor([0.0]))


def test_invalid_query_shape_and_location(scientific):
    ag, qb, _ = scientific
    access = qb.NoisyAccess(ag.Tasks("value", torch.rand(2, 3)), torch.zeros(2, 3))
    with pytest.raises(AssertionError):
        access(torch.zeros(2, 1))
    with pytest.raises(AssertionError):
        access(torch.tensor([-0.1, 0.5]))


def test_unqueried_hidden_bit_cannot_leak(scientific):
    ag, _, _ = scientific
    torch.manual_seed(18)
    model = ag.Learner("fixed", "address")
    with torch.no_grad():
        model.locations.copy_(torch.tensor([0.25, 0.5]))
    z0 = torch.tensor([[0.34, 0.28, 0.0]])
    z1 = z0.clone()
    z1[:, 2] = 1
    t0, t1 = ag.Tasks("address", z0), ag.Tasks("address", z1)
    c0, c1 = model.collect(t0.query, 1), model.collect(t1.query, 1)
    assert torch.equal(c0, c1)
    x = torch.linspace(0, 1, 17)[None]
    assert torch.equal(model.reconstruct(c0, x), model.reconstruct(c1, x))


def test_query_and_decoder_optimizer_paths_and_serialization(scientific):
    ag, qb, _ = scientific
    torch.manual_seed(21)
    model = qb.BudgetLearner("guided", 3)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    latent = torch.rand(16, 3)
    for _ in range(3):
        task = ag.Tasks("value_linear", latent)
        context = model.collect(qb.NoisyAccess(task, torch.zeros(16, 3)), 16)
        x = ag.evaluation_points(task, 17)
        loss = (model.reconstruct(context, x) - task.values(x).detach()).square().mean()
        loss = loss + (context[:, 2, 0] - task.address).square().mean()
        optimizer.zero_grad()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
    for component in ("decoder.0.weight", "query_map.0.weight", "query_map.4.weight"):
        assert not torch.equal(before[component], dict(model.named_parameters())[component])
    checkpoint = io.BytesIO()
    torch.save(model.state_dict(), checkpoint)
    checkpoint.seek(0)
    clone = qb.BudgetLearner("guided", 3)
    clone.load_state_dict(torch.load(checkpoint, weights_only=True))
    task = ag.Tasks("value", latent)
    context = model.collect(qb.NoisyAccess(task, torch.zeros(16, 3)), 16)
    assert torch.equal(model.reconstruct(context, x), clone.reconstruct(context, x))
    # Batched decoder outputs can differ by rounding when GEMM batch shape changes.
    batch = model.reconstruct(context, x).detach().numpy()
    separate = np.concatenate(
        [model.reconstruct(context[i : i + 1], x[i : i + 1]).detach().numpy() for i in range(16)]
    )
    np.testing.assert_allclose(batch, separate, rtol=0, atol=1e-6)


def test_seeded_noise_prefix_and_zero_noise_repeats(scientific):
    ag, qb, qs = scientific
    a, noise = qb.data(5, 2)
    b, again = qb.data(5, 2)
    assert torch.equal(a, b) and torch.equal(noise, again)
    old_slots = qs.SLOTS
    try:
        qs.SLOTS = 26
        larger_tasks, longer_noise = qs.data(5, 2)
        assert torch.equal(larger_tasks, a)
        assert torch.equal(longer_noise[:, :, :14], noise)
    finally:
        qs.SLOTS = old_slots
    model = qb.BudgetLearner("grid", 3)
    _, arrays, _ = qb.evaluate(model, "value", {"depth": 4, "delta": 0.04}, 0, a, noise, ngrid=17)
    assert all(np.array_equal(values[0], values[1]) for values in arrays.values())


@pytest.mark.parametrize("family", ["value", "address"])
def test_constructed_relu_query_rules(scientific, family):
    ag, _, _ = scientific
    from compiled_queries import set_exact_query_weights

    model = ag.Learner("adaptive", family).double()
    set_exact_query_weights(model)
    cue = torch.arange(65, dtype=torch.float64) / 64
    latent = torch.stack((cue, torch.full_like(cue, 0.375), torch.ones_like(cue)), dim=1)
    task = ag.Tasks(family, latent)
    context = model.collect(task.query, len(cue))
    torch.testing.assert_close(context[:, 2], torch.full_like(cue, 0.25), atol=0, rtol=0)
    torch.testing.assert_close(context[:, 4], task.address, atol=1e-12, rtol=0)
