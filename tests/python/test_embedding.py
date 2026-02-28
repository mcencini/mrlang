"""Tests for the embedding module (PythonOperator inside solver pipelines)."""

import torch

from mrlang.embedding import PythonOperator
from mrlang.iter import CG
from mrlang.linop import Diagonal


class TestEmbeddingIntegration:
    """Verify that PythonOperator works seamlessly inside solver loops."""

    def test_python_operator_in_cg(self):
        """CG should converge even when the operator is a PythonOperator."""
        torch.manual_seed(0)
        d = 1.0 + torch.rand(16)

        # Wrap as PythonOperator (low-performance path)
        A = PythonOperator(
            forward_fn=lambda x: d * x,
            adjoint_fn=lambda x: d * x,
        )

        x_true = torch.randn(16)
        y = A.forward(x_true)

        x = CG(A, niter=50, tol=1e-8).run(y)
        assert torch.allclose(x, x_true, atol=1e-3)

    def test_compose_python_and_native(self):
        """Compose a PythonOperator with a native operator, then solve."""
        d_native = torch.tensor([2.0, 3.0, 4.0, 5.0])
        d_custom = torch.tensor([1.0, 0.5, 0.25, 0.125])

        native_op = Diagonal(d_native)
        custom_op = PythonOperator(
            forward_fn=lambda x: d_custom * x,
            adjoint_fn=lambda x: d_custom * x,
        )

        composed = native_op @ custom_op  # D_native * D_custom
        x_true = torch.randn(4)
        y = composed.forward(x_true)

        x = CG(composed, niter=50, tol=1e-8).run(y)
        assert torch.allclose(x, x_true, atol=1e-3)
