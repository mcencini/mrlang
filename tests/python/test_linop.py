"""Tests for linear operators and operator algebra."""

import torch
from mrlang.embedding import PythonOperator
from mrlang.linop import (
    BlockDiag,
    Concat,
    Diagonal,
    Identity,
    Masking,
    Scaling,
    Stack,
    Zero,
)
from mrlang.linop.base import AdjointLinOp, ComposeLinOp, ScaledLinOp, SumLinOp

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _adjoint_test(op, shape, dtype=torch.float32, atol=1e-5):
    """Check the adjoint identity: <Ax, y> == <x, A^H y>."""
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=dtype)
    y = torch.randn(shape, dtype=dtype)
    Ax = op.forward(x)
    AHy = op.adjoint(y)
    lhs = torch.dot(Ax.flatten(), y.flatten())
    rhs = torch.dot(x.flatten(), AHy.flatten())
    err = abs(lhs - rhs)
    assert torch.allclose(lhs, rhs, atol=atol), f"|<Ax,y> - <x,A^Hy>| = {err}"


def _adjoint_test_complex(op, shape, atol=1e-5):
    """Adjoint identity for complex tensors: <Ax, y> == <x, A^H y>."""
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.cfloat)
    y = torch.randn(shape, dtype=torch.cfloat)
    Ax = op.forward(x)
    AHy = op.adjoint(y)
    lhs = torch.dot(Ax.flatten().conj(), y.flatten())
    rhs = torch.dot(x.flatten().conj(), AHy.flatten())
    err = abs(lhs - rhs)
    assert torch.allclose(lhs, rhs, atol=atol), f"|<Ax,y> - <x,A^Hy>| = {err}"


# ------------------------------------------------------------------
# Identity
# ------------------------------------------------------------------


class TestIdentity:
    def test_forward(self):
        op = Identity()
        x = torch.tensor([1.0, 2.0, 3.0])
        assert torch.equal(op.forward(x), x)

    def test_adjoint(self):
        op = Identity()
        _adjoint_test(op, (10,))

    def test_normal(self):
        op = Identity()
        x = torch.tensor([1.0, 2.0, 3.0])
        assert torch.equal(op.normal(x), x)


# ------------------------------------------------------------------
# Diagonal
# ------------------------------------------------------------------


class TestDiagonal:
    def test_forward(self):
        d = torch.tensor([2.0, 3.0, 4.0])
        op = Diagonal(d)
        x = torch.ones(3)
        assert torch.allclose(op.forward(x), d)

    def test_adjoint_real(self):
        d = torch.tensor([2.0, 3.0, 4.0])
        _adjoint_test(Diagonal(d), (3,))

    def test_adjoint_complex(self):
        d = torch.tensor([1 + 2j, 3 + 4j], dtype=torch.cfloat)
        _adjoint_test_complex(Diagonal(d), (2,))

    def test_normal(self):
        d = torch.tensor([2.0, 3.0])
        op = Diagonal(d)
        x = torch.ones(2)
        expected = d**2 * x
        assert torch.allclose(op.normal(x), expected)


# ------------------------------------------------------------------
# Scaling
# ------------------------------------------------------------------


class TestScaling:
    def test_forward(self):
        op = Scaling(3.0)
        x = torch.ones(4)
        assert torch.allclose(op.forward(x), 3.0 * x)

    def test_adjoint(self):
        _adjoint_test(Scaling(2.5), (5,))

    def test_normal(self):
        op = Scaling(3.0)
        x = torch.ones(3)
        assert torch.allclose(op.normal(x), 9.0 * x)


# ------------------------------------------------------------------
# Masking
# ------------------------------------------------------------------


class TestMasking:
    def test_forward(self):
        mask = torch.tensor([True, False, True])
        op = Masking(mask)
        x = torch.tensor([1.0, 2.0, 3.0])
        assert torch.allclose(op.forward(x), torch.tensor([1.0, 0.0, 3.0]))

    def test_adjoint(self):
        mask = torch.tensor([True, False, True, False, True])
        _adjoint_test(Masking(mask), (5,))

    def test_self_adjoint(self):
        mask = torch.tensor([True, False, True])
        op = Masking(mask)
        x = torch.randn(3)
        assert torch.equal(op.forward(x), op.adjoint(x))


# ------------------------------------------------------------------
# Operator algebra
# ------------------------------------------------------------------


class TestOperatorAlgebra:
    def test_adjoint_property(self):
        d = torch.tensor([1.0, 2.0, 3.0])
        op = Diagonal(d)
        adj = op.H
        assert isinstance(adj, AdjointLinOp)
        x = torch.ones(3)
        assert torch.allclose(adj.forward(x), op.adjoint(x))

    def test_adjoint_of_adjoint(self):
        d = torch.tensor([1.0, 2.0])
        op = Diagonal(d)
        assert op.H.H is op

    def test_compose(self):
        d1 = torch.tensor([2.0, 3.0])
        d2 = torch.tensor([4.0, 5.0])
        composed = Diagonal(d1) @ Diagonal(d2)
        assert isinstance(composed, ComposeLinOp)
        x = torch.ones(2)
        expected = d1 * d2 * x
        assert torch.allclose(composed.forward(x), expected)

    def test_compose_adjoint(self):
        d1 = torch.tensor([2.0, 3.0, 4.0])
        d2 = torch.tensor([5.0, 6.0, 7.0])
        composed = Diagonal(d1) @ Diagonal(d2)
        _adjoint_test(composed, (3,))

    def test_sum(self):
        d1 = torch.tensor([1.0, 2.0])
        d2 = torch.tensor([3.0, 4.0])
        summed = Diagonal(d1) + Diagonal(d2)
        assert isinstance(summed, SumLinOp)
        x = torch.ones(2)
        expected = (d1 + d2) * x
        assert torch.allclose(summed.forward(x), expected)

    def test_sum_adjoint(self):
        d1 = torch.tensor([1.0, 2.0, 3.0])
        d2 = torch.tensor([4.0, 5.0, 6.0])
        summed = Diagonal(d1) + Diagonal(d2)
        _adjoint_test(summed, (3,))

    def test_scale(self):
        d = torch.tensor([1.0, 2.0])
        op = Diagonal(d)
        scaled = 3.0 * op
        assert isinstance(scaled, ScaledLinOp)
        x = torch.ones(2)
        assert torch.allclose(scaled.forward(x), 3.0 * d * x)

    def test_scale_adjoint(self):
        d = torch.tensor([1.0, 2.0, 3.0])
        scaled = 2.5 * Diagonal(d)
        _adjoint_test(scaled, (3,))

    def test_mul(self):
        op = Identity()
        scaled = op * 5.0
        x = torch.ones(3)
        assert torch.allclose(scaled.forward(x), 5.0 * x)


# ------------------------------------------------------------------
# PythonOperator
# ------------------------------------------------------------------


class TestPythonOperator:
    def test_forward_adjoint(self):
        A = PythonOperator(
            forward_fn=lambda x: 2 * x,
            adjoint_fn=lambda x: 2 * x,
        )
        x = torch.tensor([1.0, 2.0, 3.0])
        assert torch.allclose(A.forward(x), 2 * x)
        assert torch.allclose(A.adjoint(x), 2 * x)

    def test_adjoint_consistency(self):
        A = PythonOperator(
            forward_fn=lambda x: 3 * x,
            adjoint_fn=lambda x: 3 * x,
        )
        _adjoint_test(A, (5,))

    def test_compose_with_native(self):
        """PythonOperator composes with native LinOps via operator algebra."""
        custom = PythonOperator(
            forward_fn=lambda x: 2 * x,
            adjoint_fn=lambda x: 2 * x,
        )
        native = Diagonal(torch.tensor([3.0, 4.0]))
        composed = native @ custom
        x = torch.ones(2)
        expected = torch.tensor([6.0, 8.0])
        assert torch.allclose(composed.forward(x), expected)


# ------------------------------------------------------------------
# Zero
# ------------------------------------------------------------------


class TestZero:
    def test_forward(self):
        op = Zero((3,), (5,))
        x = torch.ones(3)
        out = op.forward(x)
        assert out.shape == (5,)
        assert torch.equal(out, torch.zeros(5))

    def test_adjoint(self):
        op = Zero((3,), (5,))
        y = torch.ones(5)
        out = op.adjoint(y)
        assert out.shape == (3,)
        assert torch.equal(out, torch.zeros(3))


# ------------------------------------------------------------------
# Stack (replaces VStack)
# ------------------------------------------------------------------


class TestStack:
    def test_forward(self):
        d1 = torch.tensor([2.0, 3.0])
        d2 = torch.tensor([4.0, 5.0])
        op = Stack([Diagonal(d1), Diagonal(d2)])
        x = torch.ones(2)
        out = op.forward(x)
        assert torch.allclose(out, torch.tensor([2.0, 3.0, 4.0, 5.0]))

    def test_adjoint(self):
        d1 = torch.tensor([2.0, 3.0])
        d2 = torch.tensor([4.0, 5.0])
        op = Stack([Diagonal(d1), Diagonal(d2)])
        op.forward(torch.ones(2))
        y = torch.tensor([1.0, 1.0, 1.0, 1.0])
        out = op.adjoint(y)
        assert torch.allclose(out, torch.tensor([6.0, 8.0]))

    def test_adjoint_consistency(self):
        """<Ax, y> == <x, A^H y> for Stack."""
        d1 = torch.tensor([1.0, 2.0, 3.0])
        d2 = torch.tensor([4.0, 5.0, 6.0])
        op = Stack([Diagonal(d1), Diagonal(d2)])
        torch.manual_seed(0)
        x = torch.randn(3)
        Ax = op.forward(x)
        y = torch.randn(6)
        AHy = op.adjoint(y)
        lhs = torch.dot(Ax, y)
        rhs = torch.dot(x, AHy)
        assert torch.allclose(lhs, rhs, atol=1e-5)

    def test_three_ops(self):
        ops = [Scaling(float(i + 1)) for i in range(3)]
        op = Stack(ops)
        x = torch.tensor([10.0])
        out = op.forward(x)
        assert torch.allclose(out, torch.tensor([10.0, 20.0, 30.0]))

    def test_axis_1(self):
        """Stack along axis=1 for 2D tensors."""
        d1 = torch.tensor([[2.0, 3.0]])  # 1x2
        d2 = torch.tensor([[4.0, 5.0]])  # 1x2

        class ScaleOp(Identity):
            def __init__(self, s):
                self._s = s

            def forward(self, x):
                return self._s * x

            def adjoint(self, x):
                return self._s * x

        op = Stack([ScaleOp(d1), ScaleOp(d2)], axis=1)
        x = torch.ones(1, 2)
        out = op.forward(x)
        assert out.shape == (1, 4)
        expected = torch.tensor([[2.0, 3.0, 4.0, 5.0]])
        assert torch.allclose(out, expected)


# ------------------------------------------------------------------
# Concat (replaces HStack)
# ------------------------------------------------------------------


class TestConcat:
    def test_forward(self):
        d1 = torch.tensor([2.0, 3.0])
        d2 = torch.tensor([4.0, 5.0])
        op = Concat([Diagonal(d1), Diagonal(d2)], splits=[2, 2])
        x = torch.tensor([1.0, 1.0, 1.0, 1.0])
        out = op.forward(x)
        assert torch.allclose(out, torch.tensor([6.0, 8.0]))

    def test_adjoint(self):
        d1 = torch.tensor([2.0, 3.0])
        d2 = torch.tensor([4.0, 5.0])
        op = Concat([Diagonal(d1), Diagonal(d2)], splits=[2, 2])
        y = torch.tensor([1.0, 1.0])
        out = op.adjoint(y)
        assert torch.allclose(out, torch.tensor([2.0, 3.0, 4.0, 5.0]))

    def test_adjoint_consistency(self):
        """<Ax, y> == <x, A^H y> for Concat."""
        d1 = torch.tensor([1.0, 2.0])
        d2 = torch.tensor([3.0, 4.0])
        op = Concat([Diagonal(d1), Diagonal(d2)], splits=[2, 2])
        torch.manual_seed(0)
        x = torch.randn(4)
        y = torch.randn(2)
        Ax = op.forward(x)
        AHy = op.adjoint(y)
        lhs = torch.dot(Ax, y)
        rhs = torch.dot(x, AHy)
        assert torch.allclose(lhs, rhs, atol=1e-5)


# ------------------------------------------------------------------
# BlockDiag
# ------------------------------------------------------------------


class TestBlockDiag:
    def test_forward(self):
        d1 = torch.tensor([2.0, 3.0])
        d2 = torch.tensor([4.0, 5.0])
        op = BlockDiag([Diagonal(d1), Diagonal(d2)], splits=[2, 2])
        x = torch.tensor([1.0, 1.0, 1.0, 1.0])
        out = op.forward(x)
        assert torch.allclose(out, torch.tensor([2.0, 3.0, 4.0, 5.0]))

    def test_adjoint(self):
        d1 = torch.tensor([2.0, 3.0])
        d2 = torch.tensor([4.0, 5.0])
        op = BlockDiag([Diagonal(d1), Diagonal(d2)], splits=[2, 2])
        y = torch.tensor([1.0, 1.0, 1.0, 1.0])
        out = op.adjoint(y)
        assert torch.allclose(out, torch.tensor([2.0, 3.0, 4.0, 5.0]))

    def test_adjoint_consistency(self):
        """<Ax, y> == <x, A^H y> for BlockDiag."""
        d1 = torch.tensor([1.0, 2.0, 3.0])
        d2 = torch.tensor([4.0, 5.0])
        op = BlockDiag([Diagonal(d1), Diagonal(d2)], splits=[3, 2])
        torch.manual_seed(0)
        x = torch.randn(5)
        Ax = op.forward(x)
        y = torch.randn(5)
        AHy = op.adjoint(y)
        lhs = torch.dot(Ax, y)
        rhs = torch.dot(x, AHy)
        assert torch.allclose(lhs, rhs, atol=1e-5)
