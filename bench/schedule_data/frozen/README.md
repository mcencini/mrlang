# The frozen run of issue 412

Commit `06d19bf76a3a14cfc5ba6d1e178de08adc1d756e`, on an NVIDIA A40, once: 120 with 7 coils, 168 with 5,
216 with 6. All 56 directions of protocol v1 a size. Files as they run, archived before the run.

| file | sha256 |
|---|---|
| `frozen.py` | `379856aa387d682c2e1529d2648a00723c10b7dc69d9f002a534d8ae5b78463f` |
| `frozen_judge.py` | `1265f01d9c2aa185350b278c006a3ac7f42848fef3cbbcc633b1694a282d7931` |
| `run.json` | `908fb97e311542f9030487fe64fcc26c8ac49bee156dcfd7a157fdc409b5f17f` |

From the top folder of a checkout of the commit, with a file `COMMIT` that holds its hash, alone on the card:

    for i in 0 1 2; do for k in $(seq 60); do [ -e out$i.jsonl.end ] && break
      MRLANG_WISDOM=$PWD/wisdom$i.json OMP_NUM_THREADS=8 PYTHONPATH=src:src/tests:. python -u frozen.py out$i.jsonl --frozen run.json --pair $i
    done; done
    python frozen_judge.py out0.jsonl out1.jsonl out2.jsonl

The inner loop goes on behind a row that ended the process. No row runs twice.
