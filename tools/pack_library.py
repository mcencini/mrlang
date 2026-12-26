"""Pack a library that is over the 100 MB GitHub takes a file, for the repository:

    python tools/pack_library.py src/mrlang/_kernels/lines_cuda.so

writes lines_cuda.so.xz beside it.  A checkout, or an installed wheel, unpacks it at
first use (``mrlang._packed``).

The kernels repeat each other's code, but tens of megabytes apart: xz looks back 128
MiB in place of its usual 8, which makes lines_cuda.so a quarter smaller.  Unpacking
holds as much for a moment."""

import lzma
import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

from mrlang import _packed

FAR = [{"id": lzma.FILTER_LZMA2, "preset": 6, "dict_size": 128 << 20}]

for name in sys.argv[1:]:
    library = pathlib.Path(name)
    packed = library.with_name(library.name + ".xz")
    opened = library.open("rb"), lzma.open(packed, "wb", filters=FAR)
    with opened[0] as source, opened[1] as target:
        shutil.copyfileobj(source, target, 1 << 20)
    _packed.belongs(library)
    sizes = (p.stat().st_size / 1e6 for p in (library, packed))
    print("{}: {:.1f} MB, packed {:.1f} MB".format(library.name, *sizes))
