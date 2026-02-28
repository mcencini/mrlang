"""Tests for proximal operators."""

import torch

from mrlang.prox import L1, L2


class TestL1:
    def test_soft_threshold_real(self):
        prox = L1(lamda=1.0)
        x = torch.tensor([-3.0, -0.5, 0.0, 0.5, 3.0])
        result = prox(1.0, x)
        expected = torch.tensor([-2.0, 0.0, 0.0, 0.0, 2.0])
        assert torch.allclose(result, expected)

    def test_soft_threshold_complex(self):
        prox = L1(lamda=1.0)
        # |z| = 5, threshold = 1 → scale = 4/5
        x = torch.tensor([3.0 + 4.0j], dtype=torch.cfloat)
        result = prox(1.0, x)
        expected = x * (4.0 / 5.0)
        assert torch.allclose(result, expected, atol=1e-5)

    def test_zero_at_threshold(self):
        prox = L1(lamda=2.0)
        x = torch.tensor([2.0])
        result = prox(1.0, x)
        assert torch.allclose(result, torch.tensor([0.0]))

    def test_lamda_scaling(self):
        prox = L1(lamda=0.5)
        x = torch.tensor([3.0])
        # threshold = alpha * lamda = 2.0 * 0.5 = 1.0
        result = prox(2.0, x)
        expected = torch.tensor([2.0])
        assert torch.allclose(result, expected)


class TestL2:
    def test_shrinkage(self):
        prox = L2(lamda=1.0)
        x = torch.tensor([6.0])
        # result = 6 / (1 + 2*1*1) = 6/3 = 2
        result = prox(1.0, x)
        expected = torch.tensor([2.0])
        assert torch.allclose(result, expected)

    def test_identity_at_zero_lamda(self):
        prox = L2(lamda=0.0)
        x = torch.randn(5)
        result = prox(1.0, x)
        assert torch.allclose(result, x)

    def test_lamda_scaling(self):
        prox = L2(lamda=2.0)
        x = torch.tensor([10.0])
        # result = 10 / (1 + 2*0.5*2) = 10/3
        result = prox(0.5, x)
        expected = torch.tensor([10.0 / 3.0])
        assert torch.allclose(result, expected)
