/* The same rules without MLIR, in the manner of runtime/common/rules.h: a
 * product is a vector of plain factors, a rule takes a run of neighbours. */
#include "words.h"

#include <array>
#include <map>
#include <memory>
#include <tuple>
#include <vector>

namespace {

struct Factor;
using Product = std::vector<Factor>;

struct Factor {
	int64_t kind = 0, adjoint = 0, a = -1, b = -1, axis = 0, flag = 0;
	int64_t in = 0, out = 0, rank_a = 0;
	std::shared_ptr<const std::vector<Product>> terms; /* Sum */

	bool fans_out() const { return (Multiply == kind) && (in < out); }
	bool operator==(const Factor& o) const
	{
		return std::tie(kind, adjoint, a, b, axis, flag, in, out, terms)
		    == std::tie(o.kind, o.adjoint, o.a, o.b, o.axis, o.flag, o.in, o.out, o.terms);
	}
};

Factor turned(Factor f)
{
	f.adjoint = !f.adjoint;
	return f;
}
bool pair(const Factor& left, const Factor& right) { return left.adjoint && !right.adjoint && (left == turned(right)); }

/* Weights to make before the first application, each once. */
struct Made {
	std::vector<std::array<int64_t, 4>> list;
	std::map<std::array<int64_t, 4>, int64_t> known;

	int64_t operator()(int64_t recipe, int64_t a, int64_t b, int64_t set)
	{
		std::array<int64_t, 4> r{ recipe, a, b, set };
		auto [it, fresh] = known.insert({ r, MADE + (int64_t)list.size() });
		if (fresh)
			list.push_back(r);
		return it->second;
	}
};

Factor square(int64_t kind, int64_t rank, int64_t a = -1, int64_t axis = 0, int64_t flag = 0)
{
	Factor f;
	f.kind = kind;
	f.a = a;
	f.axis = axis;
	f.flag = flag;
	f.in = f.out = rank;
	return f;
}

/* Each rule: how many neighbours it takes, and what they become. */
struct Rule {
	size_t width;
	bool (*rewrite)(const Factor* r, Made& made, Product& out);
};

/* F^H F = 1. */
bool cancel_transform(const Factor* r, Made&, Product&)
{
	return (FFT == r[0].kind) && (pair(r[0], r[1]) || pair(r[1], r[0]));
}

/* C^H C = the energy of the coils. */
bool coil_energy(const Factor* r, Made& made, Product& out)
{
	if (!r[1].fans_out() || !pair(r[0], r[1]))
		return false;
	out.push_back(square(Multiply, r[1].in, made(Energy, r[1].a, -1, 0)));
	return true;
}

/* B^H M^H M B = one packed matrix at every sample (bartorch `upper_triag`). */
bool subspace_gram(const Factor* r, Made& made, Product& out)
{
	const Factor &mask = r[2], &basis = r[3];
	if ((Multiply != mask.kind) || (Mix != basis.kind) || (basis.flag & 1) || !pair(r[1], mask) || !pair(r[0], basis)
	    || (mask.in != mask.out) || (2 != basis.rank_a) || (mask.rank_a > basis.out - basis.axis))
		return false;
	out.push_back(square(Mix, basis.in, made(Gram, mask.a, basis.a, 0), basis.axis, 1));
	return true;
}

/* N^H N = a convolution: zero-filled, or a sum over frequency sets (BART's
 * low-memory Toeplitz, bartorch's cosets). */
bool toeplitz(const Factor* r, Made& made, Product& out)
{
	const Factor& n = r[1];
	if ((Nufft != n.kind) || !pair(r[0], n))
		return false;
	const int64_t rank = n.in, d = n.axis, sets = n.flag & 255;
	auto middle = [&](int64_t set) {
		const int64_t w = made(Transfer, n.a, n.b, set);
		return (n.b >= 0) ? square(Mix, rank, w, rank - d - 1, 1) : square(Multiply, rank, w);
	};
	const Factor F = square(FFT, rank, -1, d, sets ? 1 : 0);
	if (!sets) {
		const Factor Z = square(Pad, rank, -1, 0, 1);
		out = { turned(Z), turned(F), middle(-1), F, Z };
		return true;
	}
	std::vector<Product> terms;
	for (int64_t s = 0; s < sets; s++) {
		const Factor P = square(Multiply, rank, made(Ramp, -1, -1, s));
		terms.push_back({ turned(P), turned(F), middle(s), F, P });
	}
	Factor sum = square(Sum, rank, sets);
	sum.terms = std::make_shared<const std::vector<Product>>(std::move(terms));
	out.push_back(sum);
	return true;
}

/* C^H (sum of T) C = sum of C^H T C: one kernel a term, no bank of coil
 * images between them (bartorch `fused_coset`). */
bool coils_into_sum(const Factor* r, Made&, Product& out)
{
	if ((Sum != r[1].kind) || !r[2].fans_out() || !pair(r[0], r[2]))
		return false;
	std::vector<Product> terms;
	for (const Product& t : *r[1].terms) {
		Product p{ r[0] };
		p.insert(p.end(), t.begin(), t.end());
		p.push_back(r[2]);
		terms.push_back(std::move(p));
	}
	Factor sum = square(Sum, r[2].in, r[1].a);
	sum.terms = std::make_shared<const std::vector<Product>>(std::move(terms));
	out.push_back(sum);
	return true;
}

const Rule RULES[] = { { 2, cancel_transform }, { 2, coil_energy }, { 4, subspace_gram }, { 2, toeplitz }, { 3, coils_into_sum } };

void simplify(Product& p, Made& made)
{
	for (bool again = true; again;) {
		again = false;
		for (const Rule& rule : RULES)
			for (size_t i = 0; !again && (i + rule.width <= p.size()); i++) {
				Product to;
				if ((p.size() == rule.width && rule.rewrite == cancel_transform) || !rule.rewrite(&p[i], made, to))
					continue;
				p.erase(p.begin() + i, p.begin() + i + rule.width);
				p.insert(p.begin() + i, to.begin(), to.end());
				again = true;
			}
	}
}

void write(const Product& p, int64_t*& out)
{
	*out++ = p.size();
	for (const Factor& f : p) {
		for (int64_t v : { f.kind, f.adjoint, f.a, f.b, f.axis, f.flag })
			*out++ = v;
		if (f.terms)
			for (const Product& t : *f.terms)
				write(t, out);
	}
}
} // namespace

#define API extern "C" __attribute__((visibility("default")))

API int64_t rules_start() { return 1; }

API int64_t rules_normal(const int64_t* in, int64_t* out)
{
	const int64_t* const start = out;
	Product A, N;
	const int64_t n = *in++;
	for (int64_t i = 0; i < n; i++, in += WORDS) {
		Factor f;
		f.kind = in[0], f.adjoint = in[1], f.a = in[2], f.b = in[3], f.axis = in[4], f.flag = in[5];
		f.in = in[6], f.out = in[7], f.rank_a = in[8];
		A.push_back(f);
	}
	for (int64_t i = n - 1; i >= 0; i--)
		N.push_back(turned(A[i]));
	N.insert(N.end(), A.begin(), A.end());
	Made made;
	simplify(N, made);
	*out++ = made.list.size();
	for (const auto& r : made.list)
		for (int64_t v : r)
			*out++ = v;
	write(N, out);
	return out - start;
}
