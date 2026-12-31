"""Linearize a readout after a generated signal program and differentiate that map.

Use existing nonlinear operator algebra, generated linear passes and torch.func
products. Explicit rules cover boundaries at which AD cannot see the program.
"""

import torch

from ._linop import LinearOperator
from ._nlop import TorchFunction, _Chain, _Linear, _Sum
from ._signal_products import _bind, _input


def _auto(fn):
    def forward(x, v):
        return torch.func.jvp(fn, (x,), (v,), strict=True)[1]

    def transpose(x, y):
        return torch.func.vjp(fn, x)[1](y)[0]

    def variation(product):
        def changed(x, d, v):
            return torch.func.jvp(lambda p: product(p, v), (x,), (d,))[1]

        return changed

    return forward, transpose, variation(forward), variation(transpose)


def _rules(stage, supplied):
    if stage._learned():
        raise ValueError(f"{stage.name} must have fixed parameters")
    if stage._jvp is None and stage._vjp is None and stage not in supplied:
        return "torch.func", _auto(stage.fn)
    pair = supplied.get(stage)
    if not (
        isinstance(pair, tuple)
        and len(pair) == 2
        and all(callable(f) for f in (stage._jvp, stage._vjp, *pair))
    ):
        raise NotImplementedError(
            f"{stage.name} needs jvp, vjp and a (mixed, mixed_vjp) rule pair"
        )
    return "explicit", (stage._jvp, stage._vjp, *pair)


class _Readout:
    def __init__(self, op, x, d, rules):
        self._nodes = []
        self._shapes = [tuple(x.shape)]
        self.passes, self.weights, self.stages = [], [], []
        self._points = [(x, d)]
        self._cache = {}
        self._used = set()
        self._rules = rules
        self._build(op, 0)
        if self._used != rules.keys():
            raise ValueError("unused mixed readout rules")
        self.signal, self.directional = self._points[-1]
        # No primal values are needed to differentiate linear stages or sums.
        live = {i for i, p in self._nodes if p is not None and len(p) == 4}
        self._points = [
            pair if i in live else (None, None) for i, pair in enumerate(self._points)
        ]
        retained = {
            v.untyped_storage().data_ptr(): v.untyped_storage().nbytes()
            for pair in [*self._points, (self.signal, self.directional)]
            for v in pair
            if v is not None
        }
        self.state_bytes = sum(retained.values())
        del self._cache, self._used, self._rules

    def _build(self, op, source):
        key = (op, source)
        if key in self._cache:
            return self._cache[key]
        if type(op) is _Chain:
            for stage in op.stages:
                source = self._build(stage, source)
            return source
        x, d = self._points[source]
        if type(op) is _Sum:
            links = [(c, self._build(stage, source)) for c, stage in op.terms]
            y, dy = (sum(c * self._points[i][j] for c, i in links) for j in (0, 1))
            self._nodes.append((links, None))
            self.stages.append(("sum", "exact"))
        else:
            if type(op) is TorchFunction:
                if x.shape != op.ishape:
                    raise ValueError("readout input shape mismatch")
                kind, products = _rules(op, self._rules)
                if kind == "explicit":
                    self._used.add(op)
                self.stages.append((op.name, kind))
                y = op.fn(x)
                dy = products[0](x, d)
            elif type(op) is _Linear or isinstance(op, LinearOperator):
                stage = op.op if type(op) is _Linear else op
                plan, back = _bind(stage, tuple(x.shape))
                self.passes.extend((plan.operator, back))
                self.weights.append(plan.weights)
                self.stages.append((type(stage).__name__, "generated"))
                products = (plan.operator, back)
                y, dy = plan.operator(x), plan.operator(d)
            else:
                raise NotImplementedError(f"no mixed rule for {type(op).__name__}")
            self._nodes.append((source, products))
        self._points.append(
            tuple(_input(t, op.oshape, torch.complex64) for t in (y, dy))
        )
        self._shapes.append(op.oshape)
        dest = len(self._nodes)
        self._cache[key] = dest
        return dest

    def _step(self, products, i, j, v, dv, adjoint):
        # Linear stages have two products and zero curvature. For a smooth
        # stage R also differentiate D R (or its transpose) along d.
        if torch.is_inference_mode_enabled():
            raise ValueError("readout products need AD outside inference mode")
        x, d = self._points[i]
        shape = self._shapes[i if adjoint else j]

        def check(t):
            return _input(t, shape, torch.complex64)

        def apply(u):
            f = products[adjoint]
            return check(f(u) if len(products) == 2 else f(x, u))

        y = apply(v)
        if dv is None:
            return y, None
        dy = apply(dv)
        if len(products) == 4:
            dy = check(dy + check(products[2 + adjoint](x, d, v)))
        return y, dy

    def push(self, v, dv=None):
        values = [(v, dv)]
        for j, (source, products) in enumerate(self._nodes, 1):
            if products is None:

                def combine(k, source=source):
                    return sum(c * values[i][k] for c, i in source)

                pair = combine(0), None if dv is None else combine(1)
            else:
                pair = self._step(products, source, j, *values[source], False)
            values.append(pair)
        return _input(
            values[-1][int(dv is not None)], self._shapes[-1], torch.complex64
        )

    def pull(self, y, mixed=False):
        y = _input(y, self._shapes[-1], torch.complex64)
        values = [None] * len(self._nodes) + [
            (y, torch.zeros_like(y) if mixed else None)
        ]

        def add(i, v, dv):
            if values[i] is not None:
                v = values[i][0] + v
                if mixed:
                    dv = values[i][1] + dv
            values[i] = v, dv

        for j in range(len(self._nodes), 0, -1):
            source, products = self._nodes[j - 1]
            y, dy = values[j]
            if products is None:
                for c, i in source:
                    a = c.conjugate()
                    add(i, a * y, a * dy if mixed else None)
            else:
                add(source, *self._step(products, source, j, y, dy, True))
        return values[0]
