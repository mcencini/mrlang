#!/bin/bash
# Times each part of the low-rank step: by hand (main) and by the steps on patches (now, #378).
# run.sh MAIN NOW: folders that hold runtime/ of 5cb27333 and of 33df4bcf, copies of their own,
# since three files are put into them.  Needs nvcc on the PATH and a free card.
set -e
here=$(cd "$(dirname "$0")" && pwd); main=$1; now=$2
cp "$here/main_phases.cu" "$main/runtime/cuda/phases.cu"
cp "$here/now_phases.cu" "$now/runtime/cuda/phases.cu"
cp "$here/now_patches.h" "$now/runtime/cuda/patches.h"
for w in "$main" "$now"; do for f in "" -DPHASES; do
  (cd "$w/runtime/cuda" && nvcc -O3 -std=c++17 -w -gencode arch=compute_86,code=sm_86 $f phases.cu -o "phases$f")
done; done
for turn in 1 2; do for f in "" -DPHASES; do for w in "$main" "$now"; do
  "$w/runtime/cuda/phases$f" 32 128 8; "$w/runtime/cuda/phases$f" 16 192 8
done; done; done
