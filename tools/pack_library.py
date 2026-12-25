"""Pack a library that is over the 100 MB GitHub takes a file, for the repository:

    python tools/pack_library.py src/mrlang/_kernels/lines_cuda.so

writes lines_cuda.so.xz beside it.  A checkout unpacks it at first use
(``mrlang._packed``); wheels hold the library itself."""

import lzma
import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

from mrlang import _packed

for name in sys.argv[1:]:
    library = pathlib.Path(name)
    packed = library.with_name(library.name + ".xz")
    with library.open("rb") as source, lzma.open(packed, "wb") as target:
        shutil.copyfileobj(source, target, 1 << 20)
    _packed.belongs(library)
    sizes = (p.stat().st_size / 1e6 for p in (library, packed))
    print("{}: {:.1f} MB, packed {:.1f} MB".format(library.name, *sizes))
