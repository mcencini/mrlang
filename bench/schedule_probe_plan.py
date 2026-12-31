"""Private forced handles must follow the operator's invalidation contract."""

from mrlang import _composed


def forced(op, device, name):
    """Renew before each use. Keep the same forced name across cache drops."""
    op._renew()
    key = ("schedule_probe", device, name)
    if key not in op._kept:
        op._kept[key] = _composed.composed(op, device, name)
    return op._kept[key]
