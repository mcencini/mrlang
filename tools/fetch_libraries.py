#!/usr/bin/env python3
"""The Linux x86-64 libraries that GitHub built, into src/mrlang/_kernels.

    python tools/fetch_libraries.py           # of main's newest build
    python tools/fetch_libraries.py --run ID  # of one run of the workflow `wheels`
    python tools/fetch_libraries.py --host    # none for NVIDIA cards, 1/7

The repository carries no library.  Those of `main` fit a branch as far as it leaves the
sources of kernels alone: build what a change touches after this (src/README.md).
Needs GitHub's command line tool, `gh`, signed in.  GitHub keeps the files for a week.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
import zipfile

REPOSITORY = "mcencini/mrlang"
OUT = pathlib.Path(__file__).resolve().parent.parent / "src" / "mrlang" / "_kernels"
NAMES = ("kernels", "modules", "rewriter", "lines-host", "lines")


def asked(path: str):
    run = ["gh", "api", f"repos/{REPOSITORY}/{path}"]
    return json.loads(subprocess.run(run, check=True, stdout=subprocess.PIPE).stdout)


def artifacts(run: int) -> dict[str, int]:
    """The libraries' archives of a run: name and number."""
    found = asked(f"actions/runs/{run}/artifacts?per_page=100")["artifacts"]
    return {a["name"]: a["id"] for a in found if not a["expired"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch the libraries GitHub built.")
    parser.add_argument("--run", type=int)
    parser.add_argument("--host", action="store_true", help="nothing for a card")
    parser.add_argument("--out", type=pathlib.Path, default=OUT)
    args = parser.parse_args()
    wanted = [f"{n}-linux-x86_64" for n in NAMES if not (args.host and n == "lines")]
    if args.run:
        runs = [asked(f"actions/runs/{args.run}")]
    else:
        path = "actions/workflows/wheels.yml/runs?branch=main&event=push&per_page=20"
        runs = asked(path)["workflow_runs"]
    for run in runs:
        there = artifacts(run["id"])
        if all(name in there for name in wanted):
            break
    else:
        sys.exit(f"no run has {', '.join(wanted)}")
    print(f"{run['head_sha'][:8]} ({run['head_branch']}, {run['created_at']})")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in wanted:
        with tempfile.NamedTemporaryFile(suffix=".zip") as file:
            get = f"repos/{REPOSITORY}/actions/artifacts/{there[name]}/zip"
            subprocess.run(["gh", "api", get], check=True, stdout=file)
            with zipfile.ZipFile(file.name) as archive:
                for member in archive.namelist():
                    if member.endswith("/") or (args.host and "_cuda" in member):
                        continue
                    to = args.out / pathlib.Path(member).name
                    # A packed or older library beside it would be taken in its place.
                    to.with_name(f"{to.name}.xz").unlink(missing_ok=True)
                    to.with_name(f"{to.name}.from").unlink(missing_ok=True)
                    to.write_bytes(archive.read(member))
                    to.chmod(0o755)
                    print(f"  {to.name}")


if __name__ == "__main__":
    main()
