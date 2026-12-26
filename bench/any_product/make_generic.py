# ruff: noqa: E501
"""One kernel for any factors, made from the kernel the compiler wrote for one product.

    python bench/any_product/make_generic.py UNIT.cu OUT.cu NAME

Replaces what a generated unit (``tools/build_lines.py --emit``) loads, does in the middle
and stores by lists read at run time (listed.h).  Its passes and its host's side stay as
they are.  A trial: were it to stay, ``mri-emit-lines`` would write this itself.
"""

import pathlib
import re
import sys

STRUCTS = """
struct In {
	Run r;
	cplx* out;
	MRLANG_DEVICE cplx load(size_t g) const { return r.lists.load(r.src[g], g, COORDS_N); }
	MRLANG_DEVICE cplx load(size_t g, unsigned a, unsigned b, unsigned c) const { return r.lists.load(r.src[g], g, a, b, c); }
	MRLANG_DEVICE cplx load_kept(size_t g, unsigned a, unsigned b, unsigned c, cplx* slot) const { return r.lists.there(r.src[g], g, a, b, c, slot); }
	MRLANG_DEVICE void store(size_t g, cplx v) const { out[g] = v; }
};

struct Mid {
	Run r;
	MRLANG_DEVICE cplx mid(size_t g, cplx v) const
	{
		if (r.lists.between().f0.full || (0 == r.lists.between().n))
			return r.lists.middle(v, g, 0, 0, 0);

		return r.lists.middle(v, g, COORDS_P);
	}
};

struct Out {
	Run r;
	const cplx* in;
	MRLANG_DEVICE cplx load(size_t g) const { return in[g]; }
	MRLANG_DEVICE const Last& last() const { return r.last; }
	MRLANG_DEVICE double put(size_t g, cplx v) const
	{
		cplx now = cadd(r.dst[g], cscale(v, r.scale));
		const double part = (nullptr != r.last.p) ? r.last(g, now) : 0.;

		r.dst[g] = now;
		return part;
	}
	MRLANG_DEVICE double store(size_t g, cplx v) const { return put(g, r.lists.store(v, g, COORDS_N)); }
	MRLANG_DEVICE double store(size_t g, cplx v, unsigned a, unsigned b, unsigned c) const { return put(g, r.lists.store(v, g, a, b, c)); }
	MRLANG_DEVICE cplx part(size_t g, cplx v, unsigned a, unsigned b, unsigned c) const { return cscale(r.lists.store(v, g, a, b, c), r.scale); }
	MRLANG_DEVICE cplx part_kept(size_t, cplx v, unsigned, unsigned, unsigned, const cplx* slot) const { return cscale(r.lists.back(v, slot), r.scale); }
	MRLANG_DEVICE double whole(size_t g, cplx v) const
	{
		cplx now = r.adds ? cadd(r.dst[g], v) : v;
		const double part = (nullptr != r.last.p) ? r.last(g, now) : 0.;

		r.dst[g] = now;
		return part;
	}
};

#ifndef __CUDACC__
/* Found in place of the templates of lines.cuh, by the type of what they are given. */
inline void load_run(const In op, size_t g, size_t n, cplx* __restrict v)
{
	const size_t size[3] = { SIZE_N };

	over_run<false>(op.r.lists.into(), op.r.lists.coil, size, g, n, op.r.src + g, v, 1.f);
}

inline void store_run(const Out op, size_t g, size_t n, const cplx* __restrict v)
{
	const size_t size[3] = { SIZE_N };

	over_run<true>(op.r.lists.into(), op.r.lists.coil, size, g, n, v, op.r.dst + g, op.r.scale);
}

inline void middle_run(const Mid op, cplx* row, size_t, unsigned, size_t g, unsigned from, unsigned to)
{
	const size_t size[3] = { SIZE_P };

	over_run<false>(op.r.lists.between(), 0, size, g, to - from, row + from, row + from, 1.f);
}
#endif
"""


def generic(text: str, name: str) -> str:
    old = re.search(r'extern "C" int (\w+)\(', text)[1]
    flat = "r.n[2] = 1;" in text
    text = text.replace(old, name)
    text = text.replace(
        '#include "lines.cuh"', '#include "lines.cuh"\n#include "listed.h"'
    )
    begin = text.index("struct In {")
    end = text.index("#ifdef MRLANG_LINES_CALLBACKS\nstruct Calls")
    body = STRUCTS
    if flat:
        body = body.replace("SIZE_N", "op.r.n[0], 1, op.r.n[1]")
        body = body.replace("SIZE_P", "op.r.P[0], 1, op.r.P[1]")
        for of, s in (("N", "n"), ("P", "P")):
            at = f"(unsigned)(g / r.{s}[1]), 0, (unsigned)(g % r.{s}[1])"
            body = body.replace(f"COORDS_{of}", at)
    else:
        body = body.replace("SIZE_N", "op.r.n[0], op.r.n[1], op.r.n[2]")
        body = body.replace("SIZE_P", "op.r.P[0], op.r.P[1], op.r.P[2]")
        for of, s in (("N", "n"), ("P", "P")):
            at = f"(unsigned)(g / ((size_t)r.{s}[1] * r.{s}[2])), (unsigned)(g / r.{s}[2] % r.{s}[1]), (unsigned)(g % r.{s}[2])"
            body = body.replace(f"COORDS_{of}", at)
    text = text[:begin] + body + text[end:]
    text = text.replace(
        "struct Run {",
        "struct Run {\n\t" + ("Kept" if flat else "Lists") + " lists;",
        1,
    )
    # Where the maps of a coil were set, the lists of that coil.
    text = re.sub(
        r"(\b[rq])\.w1 = [^;]*;",
        r"\1.lists = kept(c);" if flat else r"\1.lists = listed().of(c);",
        text,
    )
    text = re.sub(r"\n\t+[rq]\.w\d+ = [^;]*;", "", text)
    text = re.sub(r"\n\t\tmoved\(r\.w\d+[^\n]*", "", text)
    # Many images in one launch: a coil on is a step in the lists, not in pointers.
    text = re.sub(r"\n\t\tstepped\(q\.w\d+[^\n]*", "", text)
    text, n = re.subn(
        r"(, c\.last\.p, kc\);\n)(\t\treturn q;)",
        r"\1\t\tq.lists.coil += kc;\n\2",
        text,
    )
    assert n == ("struct Many {" in text), n
    give = f'extern "C" void {name}_lists(const void* l) {{ mrlang_lines::listed() = *(const mrlang_lines::Lists*)l; }}\n\n'
    return text.replace('extern "C" int ', give + 'extern "C" int ', 1)


if __name__ == "__main__":
    unit, out, name = sys.argv[1:]
    pathlib.Path(out).write_text(generic(pathlib.Path(unit).read_text(), name))
