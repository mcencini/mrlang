"""Offline resource sensitivity of a launch, using schedule_resources facts.

A pool sums slots over ONE compute unit, not one partition or an entire
device. A group is assumed to fit wholly in that unit. Use a pool only when
its units and allocation rules apply to this variant. In particular, do not
infer register capacities from per-thread limits or unified memory size.

The resulting ceilings are necessary conditions under the supplied model,
not predictions of achieved occupancy, throughput or launch success. Register
partitioning and competition with other work can make them optimistic.
"""

from dataclasses import dataclass

from bench.schedule_resources import Fact, check_limits


@dataclass(frozen=True)
class Pool:
    """Total capacity and allocation quantum, in the same units.

    Group memory is in bytes rounded per group. Subgroup slots are in whole
    subgroups rounded per group. Register pools count individual slots. Supplying
    one explicitly models allocation for full subgroups, rounded once per
    subgroup. For HIP, a vector register consumes one slot per lane, a
    scalar register one slot per wave. Leave unsupported pools absent.
    """

    capacity: Fact
    quantum: Fact

    def __post_init__(self):
        if self.quantum.value == 0:
            raise ValueError("zero allocation quantum")


_REGISTERS = {"cuda": ("registers",), "hip": ("vgpr", "sgpr"), "metal": ()}


def _ceil(n, d):
    return (n + d - 1) // d


def bounds(backend, facts, pools):
    """Return separate hard checks, per-pool ceilings and estimated scenarios.

    The launch facts and limits use schedule_resources.units. Pools are
    additional, independent constraints. Missing or estimated inputs do not
    constrain at_most. A known zero demand is nonbinding, not a missing fact.
    A positive at_most with unknowns is still only an upper bound.
    """
    if backend not in _REGISTERS:
        raise ValueError("expected cuda, hip or metal")
    names = ("group_memory", "subgroups", *_REGISTERS[backend])
    if pools.keys() - set(names):
        raise ValueError(f"unrecognized {backend} pool")
    checks = check_limits(backend, facts)
    ceilings, estimates, unknown, unused = {}, {}, [], []
    for name in names:
        need = facts.get(name)
        if need is not None and need.value == 0 and need.origin != "estimated":
            unused.append(name)
            continue
        keys = [] if name == "subgroups" else [name]
        if name != "group_memory":
            keys.extend(("threads", "subgroup"))
        pool = pools.get(name)
        if pool is None or any(k not in facts for k in keys):
            unknown.append(name)
            continue
        inputs = [pool.capacity, pool.quantum, *(facts[k] for k in keys)]
        if any(f.value is None for f in inputs):
            unknown.append(name)
            continue
        capacity, quantum = pool.capacity.value, pool.quantum.value
        if name == "group_memory":
            count, demand = 1, facts[name].value
        else:
            width = facts["subgroup"].value
            waves = _ceil(facts["threads"].value, width)
            if name == "subgroups":
                count, demand = 1, waves
            else:
                count = waves
                demand = facts[name].value * (1 if name == "sgpr" else width)
        allocated = count * _ceil(demand, quantum) * quantum
        if any(f.origin == "estimated" for f in inputs):
            unknown.append(name)
            if allocated:
                estimates[name] = capacity // allocated
        else:
            ceilings[name] = capacity // allocated
    return {
        "checks": checks,
        "at_most": 0 if checks["exceeded"] else min(ceilings.values(), default=None),
        "groups_per_unit": ceilings,
        "estimated_groups_per_unit": estimates,
        "unknown_pools": unknown,
        "unused_pools": unused,
    }
