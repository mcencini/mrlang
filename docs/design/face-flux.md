# Masked face diffusion on CPU (#287)

The private helper `mrlang._face_flux.face_diffusion` composes the CPU stencil
forward difference and its adjoint with PyTorch pointwise operations. For
example, on a two-dimensional grid with a periodic second axis,

```python
out = face_diffusion(x, weights, axes=(1, 0), spacing=(dy, dx),
                     boundary=("closed", "periodic"), active=mask)
```

Channel zero owns the forward horizontal faces, channel one the vertical
faces. Spacing and boundary follow grid order. The real weights can have
shape `(2,)` or `(2, *x.shape)`. A missing endpoint or an inactive voxel
closes an incident face in both directions. Two points on a periodic axis
still have two distinct faces. The mask is fixed, so an enabled face with
zero weight still contributes a weight derivative.

With masked forward difference D the result is Dᴴ(w Dx), positive
semidefinite for nonnegative weights. Setting `cubic=True` adds
Dᴴ(|Dx|² Dx) with the magnitude taken per face. Each flux contributes
opposite signs at its endpoints, conserving the sum on each connected
component. For complex fields the cubic derivative is real-linear.

`src/tests/test_face_flux.py` compares a two-sided gather with the
composition and checks derivatives in the field, weights and spacing.
This path materializes masks and face fields and makes no fusion or
performance claim.
