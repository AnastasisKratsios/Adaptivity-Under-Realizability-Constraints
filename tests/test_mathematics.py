"""Independent oracles for equations (14)-(18), (34)-(35), and Appendix F."""

from fractions import Fraction

import numpy as np
import pytest
import torch

from adaptivity.metrics import first_crossing, seed_statistics


def scalar_tent(value, depth):
    # Independent branch formula, rather than torch.minimum or the production helper.
    for _ in range(depth):
        value = 2 * value if value <= 0.5 else 2 - 2 * value
    return value


@pytest.mark.parametrize("depth", [0, 1, 4, 5])
def test_tent_dyadic_oracle(scientific, depth):
    ag, _, _ = scientific
    values = [Fraction(i, 64) for i in range(65)]
    actual = ag.tent(torch.tensor([float(v) for v in values], dtype=torch.float64), depth)
    expected = torch.tensor([float(scalar_tent(v, depth)) for v in values], dtype=torch.float64)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_hat_boundaries_and_smooth_gradient(scientific):
    ag, _, _ = scientific
    x = torch.tensor([0.375, 0.4375, 0.5, 0.5625, 0.625, 0.75], dtype=torch.float64)
    expected = torch.tensor([0, 0.5, 1, 0.5, 0, 0], dtype=torch.float64)
    torch.testing.assert_close(ag.hat(x, 0.5, 0.125), expected, rtol=0, atol=0)
    smooth = torch.tensor([0.41, 0.54, 0.8], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda z: ag.hat(z, 0.5, 0.125), (smooth,), eps=1e-6, atol=1e-8, rtol=1e-6
    )


@pytest.mark.parametrize("family", ["value", "value_linear", "address", "address_linear"])
def test_task_formula_and_batch_equivalence(scientific, family):
    ag, _, _ = scientific
    latent = torch.tensor([[0.17, 0.31, 0.2], [0.61, 0.83, 0.8]])
    task = ag.Tasks(family, latent)
    expected = []
    points = []
    for z in latent.tolist():
        if family.startswith("value"):
            a, c0, c1 = 2 / 3 + z[0] / 3, 2 / 3 + z[0] / 3, z[1]
            height = z[1] if family == "value_linear" else scalar_tent(z[1], 4)
        else:
            c0, c1 = z[:2]
            a = 2 / 3 + (z[0] if family == "address_linear" else scalar_tent(z[0], 5)) / 3
            height = int(z[2] > 0.5)
        xs = [0, 0.25, 0.5, a, a + 0.02]
        points.append(xs)
        expected.append(
            [
                sum(c * max(1 - abs(x - b) / 0.04, 0) for c, b in ((c0, 0), (c1, 0.25), (height, a)))
                for x in xs
            ]
        )
    x = torch.tensor(points)
    actual = task.values(x)
    torch.testing.assert_close(actual, torch.tensor(expected), atol=2e-6, rtol=0)
    independent = torch.cat([ag.Tasks(family, latent[i : i + 1]).values(x[i : i + 1]) for i in range(2)])
    torch.testing.assert_close(actual, independent, atol=0, rtol=0)


def test_evaluation_grid_includes_clipped_landmarks(scientific):
    ag, _, _ = scientific
    task = ag.Tasks("value", torch.tensor([[0.0, 0.5, 1.0], [1.0, 0.5, 1.0]]))
    points = ag.evaluation_points(task)
    assert points.shape == (2, 264)
    for row, a in zip(points.numpy(), task.address.numpy()):
        expected = np.r_[
            np.arange(257) / 256, 0.0, 0.25, a, np.clip(a + 0.04 * np.array([-1, -0.5, 0.5, 1]), 0, 1)
        ]
        np.testing.assert_allclose(row, expected, atol=8e-8, rtol=0)
    assert points.max() == 1 and points.min() == 0


@pytest.mark.parametrize("budget", [3, 6, 7, 14, 26])
def test_reference_grid_and_coverage_bound(scientific, budget):
    _, qb, _ = scientific
    expected = [0, 0.25] + [2 / 3 + (j - 0.5) / (3 * (budget - 2)) for j in range(1, budget - 1)]
    np.testing.assert_allclose(qb.reference_grid(budget).numpy(), expected, atol=8e-8, rtol=0)
    # Each equal cell has radius 1/[6(N-2)]; seven calls cross delta=.04.
    radius = Fraction(1, 6 * (budget - 2))
    assert (radius < Fraction(1, 25)) == (budget >= 7)


@pytest.mark.parametrize(
    "levels,errors,threshold,status,noise",
    [
        ([0, 0.1, 0.2], [0.2, 0.3, 0.4], 0.1, "not_reached_at_zero", None),
        ([0, 0.1, 0.2], [0.1, 0.1, 0.1], 0.1, "right_censored", 0.2),
        ([0, 0.1, 0.2], [0.1, 0.2, 0.05], 0.15, "bracketed", 0.05),
        ([0, 0.1, 0.2], [0.1, 0.1, 0.2], 0.1, "bracketed", 0.1),
        ([0, 0.1], [0.1, 0.2], 0.1, "bracketed", 0),
    ],
)
def test_first_crossing_not_last_crossing(levels, errors, threshold, status, noise):
    result = first_crossing(levels, errors, threshold)
    assert result["status"] == status
    assert result["noise"] is None if noise is None else result["noise"] == pytest.approx(noise, abs=1e-14)


@pytest.mark.parametrize(
    "levels,errors,threshold",
    [
        ([0], [1], 1),
        ([0.1, 0.2], [0, 1], 1),
        ([0, 0], [0, 1], 1),
        ([0, 1], [0, float("nan")], 1),
        ([0, 1], [-1, 0], 1),
        ([0, 1], [0, 1], -1),
        ([0, 1], [0], 1),
    ],
)
def test_first_crossing_rejects_invalid_inputs(levels, errors, threshold):
    with pytest.raises(ValueError):
        first_crossing(levels, errors, threshold)


def test_mean_before_crossing_is_not_mean_of_crossings():
    levels = [0, 1, 2]
    curves = np.array([[0, 2, 2], [0, 0, 2], [0, 0, 2.0]])
    first_of_mean = first_crossing(levels, curves.mean(0), 1)["noise"]
    mean_of_first = np.mean([first_crossing(levels, y, 1)["noise"] for y in curves])
    assert first_of_mean == pytest.approx(1.25)
    assert mean_of_first == pytest.approx(7 / 6)
    assert first_of_mean != mean_of_first


def test_sample_sd_and_order_of_maximum():
    assert seed_statistics([1, 2, 3]) == (2, 1)
    errors = np.array([[0, 1], [1, 0]])
    assert errors.max(axis=1).mean() == 1
    assert errors.mean(axis=0).max() == 0.5
    with pytest.raises(ValueError):
        seed_statistics([1, 2])


def test_evaluator_zero_predictor_known_grid_error(scientific):
    ag, qb, _ = scientific
    latent = torch.tensor([[0.125, 0.25, 0.0], [0.75, 0.875, 1.0]])
    model = qb.BudgetLearner("grid", 3)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    _, arrays, _ = qb.evaluate(
        model, "value_linear", {"depth": 4, "delta": 0.04}, 0.0, latent, torch.zeros(2, 2, 14)
    )
    # Three disjoint nonnegative hats, all peaks included in X_f.
    expected = np.array([[max(2 / 3 + z[0] / 3, z[1]) for z in latent.tolist()]] * 2)
    np.testing.assert_allclose(arrays["grid_sup"], expected, atol=8e-8, rtol=0)
