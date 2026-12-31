"""Pack a library that is over the 100 MB GitHub takes a file, for the repository:

    python tools/pack_library.py src/mrlang/_kernels/lines_cuda.so

writes lines_cuda.so.xz beside it.  A checkout, or an installed wheel, unpacks it at
first use (``mrlang._packed``).

They are packed as in a wheel (``build_wheel.pack``)."""

import pathlib
import sys

from build_wheel import pack

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

from mrlang import _packed

for name in sys.argv[1:]:
    library = pathlib.Path(name)
    packed = pack(library, library.parent)
    _packed.belongs(library)
    sizes = (p.stat().st_size / 1e6 for p in (library, packed))
    print("{}: {:.1f} MB, packed {:.1f} MB".format(library.name, *sizes))
