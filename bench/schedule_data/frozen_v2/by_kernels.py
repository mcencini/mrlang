"""shot_calls.py for one case with every shot forced to its kernels:  by_kernels.py KEEP OUT.jsonl --one N CASE WAY"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mrlang import _rigid

import shot_calls

_rigid._ShotLines._taken = lambda *a, **k: None
shot_calls.main()
