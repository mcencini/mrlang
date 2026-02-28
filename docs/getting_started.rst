Getting Started
===============

Installation
------------

**Python** (CPU-only)::

   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -e ".[dev]"

**Python** (with CUDA)::

   pip install torch
   pip install -e ".[dev]"


Quick Example
-------------

.. code-block:: python

   import torch
   import mrlang
   from mrlang.iter import CG

   # Create a diagonal linear system
   d = torch.tensor([1.0, 2.0, 3.0, 4.0])
   A = mrlang.Diagonal(d)

   # Ground truth and observed data
   x_true = torch.tensor([1.0, 0.5, 0.25, 0.125])
   y = A.forward(x_true)

   # Solve with Conjugate Gradient
   x_hat = CG(A, niter=50).run(y)
   print("Reconstruction error:", (x_hat - x_true).norm().item())
