"""Independent moments for a dictionary projection across an atom boundary.

Two orthogonal real atoms suffice to separate first-order sensitivity
from the actual noise of a discontinuous selection.
"""

import math


def exact_moments(a, b, sigma):
    """Mean and packed covariance of the projection of (a, b + sigma Z).

    Z is standard normal, a > 0 is fixed. The first atom is selected when
    |b + sigma Z| <= a, the second otherwise. Integrate both Gaussian tails.
    """
    lo, hi = (-a - b) / sigma, (a - b) / sigma

    def density(z):
        return math.exp(-z * z / 2) / math.sqrt(2 * math.pi)

    p = (math.erfc(-lo / math.sqrt(2)) + math.erfc(hi / math.sqrt(2))) / 2
    z1 = density(hi) - density(lo)
    z2 = p + hi * density(hi) - lo * density(lo)
    m1, m2 = a * (1 - p), b * p + sigma * z1
    second = b * b * p + 2 * b * sigma * z1 + sigma * sigma * z2
    return (m1, m2), (a * a * p * (1 - p), -m1 * m2, second - m2 * m2)


def test_dictionary_switching_moments():
    import mrlang as mr
    import pytest
    import torch
    from mrlang._runtime import dictionary_library, moments_library
    from mrlang.uncertainty import Noisy, covariance, replicas

    if dictionary_library("cpu") is None or moments_library("cpu") is None:
        pytest.skip("needs native matching and moments modules")

    # Two near-boundary cases with opposite signs, one well inside atom 1.
    # Replicates at independent spatial sites also give independent estimates
    # of each marginal moment; average the per-site unbiased covariances.
    b = (0.96, -0.96, 2.2)
    sigma, sites = 0.2, 2048
    signal = torch.tensor([[1.0] * len(b), list(b)], dtype=torch.float32)
    signal = signal[..., None].expand(-1, -1, sites).clone()
    std = torch.tensor([0.0, sigma]).reshape(2, 1, 1)
    source = Noisy(signal, std)
    dictionary = mr.Dictionary(torch.eye(2))
    prior = mr.priors.InDictionary(dictionary)

    def project(x):
        return prior.prox(x.clone(), 1.0)

    def both(x):
        return dictionary.project(x.clone()), project(x)

    local = covariance(
        project, source, space=2, joint=True, method="gradients", check=False
    )
    pairs = ((0, 0), (0, 1), (1, 1))

    def packed(result, output):
        return torch.stack(
            [result.between((output, i), (output, j)).mean(-1) for i, j in pairs]
        )

    # With the chosen atom held fixed, the near-boundary voxels have exactly
    # zero derivative along their only noisy component. The stable voxels
    # retain that component and its variance.
    expected_local = torch.zeros(3, len(b))
    expected_local[2, -1] = sigma**2
    torch.testing.assert_close(packed(local, 0), expected_local, atol=1e-6, rtol=0)

    found = replicas(both, source, count=64, joint=True, space=2, seed=1427)
    refs = [exact_moments(1.0, v, sigma) for v in b]
    expected_mean = torch.tensor([x[0] for x in refs]).mT
    expected_cov = torch.tensor([x[1] for x in refs]).mT
    # Independent sampling at 64 * 2048 sites per case; the absolute margin
    # is for Monte Carlo sampling, not a relaxation of derivative accuracy.
    for output in (0, 1):
        torch.testing.assert_close(
            found.value[output].mean(-1), expected_mean, atol=0.008, rtol=0
        )
        torch.testing.assert_close(
            packed(found, output), expected_cov, atol=0.008, rtol=0
        )
    torch.testing.assert_close(found.value[0], found.value[1], atol=0, rtol=0)
    torch.testing.assert_close(packed(found, 0), packed(found, 1), atol=0, rtol=0)
    # First order misses real uncertainty near a change of atom, including
    # correlations of either sign. Far from the boundary it agrees.
    assert bool((packed(found, 0)[0, :2] > 0.2).all())
    assert packed(found, 0)[1, 0] < -0.2
    assert packed(found, 0)[1, 1] > 0.2
