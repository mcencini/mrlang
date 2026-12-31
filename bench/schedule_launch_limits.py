"""Offline CUDA 12.6 block requirements from one cuobjdump -elf image.

These are necessary constraints only. Device limits, dynamic shared
memory and occupancy are separate. Never infer launchability here.
"""

import argparse
import json
import math
import re
from pathlib import Path

from bench.schedule_resources import integer


def _dimensions(values):
    if len(values) != 3 or any(not integer(v) or v <= 0 for v in values):
        raise ValueError("expected three positive thread dimensions")
    return tuple(values)


def requirements(dump, arch):
    """Read the exact function names and dimensional constraints of one cubin."""
    headers = re.findall(r"^64bit elf:.*$", dump, re.M)
    if len(headers) != 1 or not re.fullmatch(r"sm_[0-9]+", arch):
        raise ValueError("expected one ELF image and a numeric sm architecture")
    if not re.search(rf", sm={arch[3:]}, toolkit=126,", headers[0]):
        raise ValueError("expected matching architecture and CUDA 12.6 ELF")
    out = {}
    sections = re.split(r"^\.nv\.info\.(\S+)[ \t]*$", dump, flags=re.M)
    for symbol, body in zip(sections[1::2], sections[2::2], strict=True):
        if symbol in out:
            raise ValueError("duplicate function metadata")
        # A following section (including global metadata) ends this function.
        body = re.split(r"^\.", body, maxsplit=1, flags=re.M)[0]
        attrs = re.split(r"^[ \t]*Attribute:[ \t]*", body, flags=re.M)[1:]
        bounds = {}
        for attr in attrs:
            tag = attr.partition("\n")[0].strip()
            if tag not in ("EIATTR_REQNTID", "EIATTR_MAX_THREADS"):
                continue
            word = r"(0x[0-9a-fA-F]+)"
            match = re.match(
                r"\S+\s+Format:\s+EIFMT_SVAL\s+Value:[ \t]+"
                + r"[ \t]+".join([word] * 3)
                + r"[ \t]*(?:\n|$)",
                attr,
            )
            if not match or tag in bounds:
                raise ValueError(f"ambiguous or malformed {tag} for {symbol}")
            bounds[tag] = _dimensions([int(x, 16) for x in match.groups()])
        maximum = bounds.get("EIATTR_MAX_THREADS")
        out[symbol] = dict(
            required=bounds.get("EIATTR_REQNTID"),
            max_threads=math.prod(maximum) if maximum else None,
        )
    if not out:
        raise ValueError("missing function metadata")
    return out


def check(facts, block):
    """REQNTID constrains all three axes. MAX_THREADS bounds the product."""
    block = _dimensions(block)
    required, maximum = facts["required"], facts["max_threads"]
    if required is None and maximum is None:
        return "unknown"
    if required is not None and block != required:
        return "wrong block shape"
    if maximum is not None and math.prod(block) > maximum:
        return "too many threads"
    return "within recorded bounds"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump", type=Path)
    parser.add_argument("arch")
    parser.add_argument("symbol")
    parser.add_argument("block", nargs=3, type=int)
    args = parser.parse_args()
    facts = requirements(args.dump.read_text(), args.arch).get(args.symbol)
    if facts is None:
        parser.error("no such function in image")
    print(
        json.dumps(
            dict(
                architecture=args.arch,
                symbol=args.symbol,
                block=args.block,
                **facts,
                result=check(facts, args.block),
            )
        )
    )
