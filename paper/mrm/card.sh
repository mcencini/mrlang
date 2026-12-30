#!/bin/bash
# The paper's runs on a card, one step per call, each measurement under the lock:
#
#   PACK=delics.pack WORK=/dev/shm/paper OUT=results LOCK=~/a40.lock \
#   BART=.../bart BARTORCH=folder MACHINE="NVIDIA A40" bash paper/mrm/card.sh STEP...
#
# Steps, in the order of their worth: unpack recon export mrlang bartorch bart cg small
# images objective ablation budgets whole moba.  Not solvers.py: least_squares takes data of a
# processor.
# A step done again replaces its rows and no others, so a stop between two steps loses
# nothing.  Large files stay in WORK (30 GB, best in memory); OUT gets the results.
# BARTORCH: where `pip install --no-deps --target` put it; only its own rows see it.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
: "${WORK:?}" "${OUT:?}" "${LOCK:?}" "${MACHINE:=card}" "${LIMIT:=1500}"
mkdir -p "$WORK" "$OUT"
export MRLANG_CACHE=${MRLANG_CACHE:-$WORK/cache}  # its trials, and no one else's
held() { flock "$LOCK" timeout 3600 "$@"; }
against() {  # FOLDER NAMES... [-- MORE]
    local at=$1 names=()
    shift
    while [ $# -gt 0 ] && [ "$1" != -- ]; do names+=("$1"); shift; done
    [ $# -gt 0 ] && shift
    for name in "${names[@]}"; do
        local path=${PYTHONPATH:-}
        [ "$name" = bartorch ] && path=${BARTORCH:?}:$path
        PYTHONPATH=$path held python -u "$here/delics_against.py" run "$WORK/$at" \
            --device cuda --limit "$LIMIT" --machine "$MACHINE" --only "$name" "$@"
        mkdir -p "$OUT/$at"
        cp "$WORK/$at"/{case,cuda*}.json "$OUT/$at/"
    done
}
for step in "$@"; do
    echo "== $step $(date +%H:%M:%S)"
    case $step in
    unpack) python "$here/delics_recon.py" unpack "${PACK:?}" "$WORK" ;;
    recon)
        for turn in 1 2; do
            held python -u "$here/delics_recon.py" solve "$WORK" --device cuda \
                --name "card$turn" ${LAM:+--lam "$LAM"}
        done
        cp "$WORK"/card?.json "$WORK"/card?.maps.npz "$OUT/"
        ;;
    export)
        held python -u "$here/delics_against.py" export "$WORK" "$WORK/256" \
            --matrix 256 --device cuda ${LAM:+--lam "$LAM"}
        ;;
    mrlang) against 256 MRLang "MRLang, kernels" ;;
    bartorch) against 256 bartorch ;;
    bart) against 256 "BART, -U" BART ;;
    cg) against 256 MRLang "MRLang, kernels" bartorch "BART, -U" BART \
        -- --solver cg --iters 30 ;;
    small)
        held python -u "$here/delics_against.py" export "$WORK" "$WORK/128" \
            --matrix 128 --device cuda ${LAM:+--lam "$LAM"}
        against 128 MRLang "MRLang, kernels" bartorch "BART, -U" BART \
            -- --solver cg --iters 30 --repeats 3
        ;;
    objective)  # one function of every image that WORK still holds
        for at in "$WORK"/[0-9]*; do
            held python -u "$here/delics_against.py" objective "$at" --device cuda
            mkdir -p "$OUT/${at##*/}"
            cp "$at/cuda.objective.json" "$OUT/${at##*/}/"
        done
        ;;
    ablation)  # each of its processes takes the lock for itself
        python -u "$here/ablation.py" run "$OUT/ablation" --revision "${REVISION:?}" \
            --device cuda --lock "$LOCK" --threads 16
        ;;
    budgets)
        python -u "$here/budgets.py" run "$OUT/budgets" --revision "${REVISION:?}" \
            --base "$OUT/ablation" --device cuda --lock "$LOCK" --threads 16
        ;;
    whole)  # whole solves and fits in four stages, a lock for each process
        python -u "$here/whole.py" run "$OUT/whole" --revision "${REVISION:?}" \
            --device cuda --lock "$LOCK" --threads 16
        ;;
    moba)  # BART's nonlinear fits, by BART and by mrlang: whole processes
        PATH=$(dirname "${BART:?}"):$PATH
        for name in ${FITS:-t1 echoes flash inversion_echoes}; do
            bench=$here/../../src/tests/bench_bart_$name.py at=$WORK/moba-$name
            mkdir -p "$at" "$OUT/moba"
            # IR-FLASH.cfl and .hdr of zenodo.org/records/4060287, CC BY 4.0
            [ "$name" = t1 ] && ln -sf "${T1DATA:?}"/IR-FLASH.* "$at/"
            {
                python "$bench" "$at" prepare
                for by in bart mrlang bart mrlang; do
                    export TIMEFORMAT="$by, whole process: %R s"
                    held bash -c 'time "$@"' _ python -u "$bench" "$at" $by cuda \
                        || echo "$by failed"
                done
                python "$bench" "$at" compare
            } 2>&1 | tee "$OUT/moba/$name.txt"
        done
        ;;
    images)  # the middle slices of what every library gave, for the figures
        python - "$WORK" "$OUT" <<'P'
import pathlib, sys
import numpy as np

work, out = map(pathlib.Path, sys.argv[1:])
for at in work.glob("[0-9]*"):
    found = {f.stem: np.load(f, mmap_mode="r") for f in at.glob("cuda*.npy")}
    for kind in ("cuda ", "cuda-cg "):
        some = {k[len(kind):]: v for k, v in found.items() if k.startswith(kind)}
        if "MRLang" not in some:
            continue
        ref, said, cuts = np.asarray(some["MRLang"]), {}, {}
        for name, v in some.items():
            v = np.asarray(v)
            said[name] = float(np.linalg.norm(v - ref) / np.linalg.norm(ref))
            n = v.shape[1] // 2
            cuts[f"{name} 0"], cuts[f"{name} 1"] = v[:, n], v[:, :, n]
        np.savez_compressed(out / at.name / f"{kind.strip()}.slices.npz", **cuts)
        print(at.name, kind, "from MRLang:", said)
P
        ;;
    *) echo "no step $step" && exit 2 ;;
    esac
done
