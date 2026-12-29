"""Pair K with the fastest generated trial from one A40 development export."""

import hashlib
import json
import lzma
import math
import subprocess
from statistics import median

SOURCE = "bd8068907db63f0e49f72a46b45901e9603fc35a"
PATH = "bench/schedule_data/dev-03be1884-653.jsonl.xz"
SHA256 = "af1eb24f7ad2416c3a6381d589f7028e0a8535f0c6e1f7fcedb7afa4bc373788"


def key(name):
    if name in ("K", "kernels"):
        return "K"
    name = name.replace(": ", " / ", 1)
    return name if name.startswith(("given / ", "short / ")) else "given / " + name


def pair(row):
    trial = {key(k): v for k, v in row["trial_ms"].items()}
    public = row["public"]
    if "K" not in trial or "K" not in public["routes"]:
        return None
    if len(trial) != len(row["trial_ms"]) or not all(
        0 < x < math.inf for x in trial.values()
    ):
        raise ValueError("ambiguous or invalid trial")
    choices = [n for n in row["generated"] if key(n) in trial and n in public["routes"]]
    if not choices:
        return None
    name = min(choices, key=lambda n: trial[key(n)])
    if max(trial["K"], trial[key(name)]) >= 1:
        return None
    if len({key(n) for n in choices}) != len(choices):
        raise ValueError("ambiguous generated name")

    def elapsed(routes, n):
        samples = routes[n]["ms"]
        if len(samples) != 9 or not all(0 < x < math.inf for x in samples):
            raise ValueError("invalid round")
        return median(samples)

    a, b = (elapsed(public["routes"], n) for n in ("K", name))
    x, y = (elapsed(row["routes"], n) for n in ("K", name))
    kernel = public["ran"]["K"][0]["kernel"]
    touched = row["touched"]["public"]
    return dict(
        id=row["id"],
        block=row["block"],
        route=name,
        first=kernel.split("<")[0],
        touched=any(touched.get(n, {}).get("ms") for n in ("K", name)),
        touched_any=any(n in touched for n in ("K", name)),
        k_over_named_us=1000 * (a - x),
        p_over_named_us=1000 * (b - y),
        k_over_trial_us=1000 * (a - trial["K"]),
        p_over_trial_us=1000 * (b - trial[key(name)]),
        paired_us=1000 * ((a - trial["K"]) - (b - trial[key(name)])),
    )


def main():
    raw = subprocess.check_output(["git", "show", f"{SOURCE}:{PATH}"])
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("unexpected archive")
    for line in lzma.decompress(raw).splitlines():
        if result := pair(json.loads(line)):
            print(json.dumps(result))


if __name__ == "__main__":
    main()
