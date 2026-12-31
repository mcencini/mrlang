// CPU benchmark adapter only. All contractions are oneDNN matmul primitives.
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>

using namespace dnnl;

namespace {
struct Product {
    engine cpu{engine::kind::cpu, 0};
    stream queue{cpu};
    matmul::primitive_desc desc;
    matmul op;
    memory scratch;

    Product(int m, int k, int n, int format) {
        using type = memory::data_type;
        const type inputs[] = {type::f32, type::bf16, type::f16, type::s8};
        const auto input = inputs[format];
        const auto output = input == type::s8 ? type::s32 : type::f32;
        constexpr auto layout = memory::format_tag::ab;
        primitive_attr attr;
        attr.set_scratchpad_mode(scratchpad_mode::user);
        attr.set_fpmath_mode(fpmath_mode::strict);
        attr.set_accumulation_mode(accumulation_mode::strict);
        desc = matmul::primitive_desc(cpu,
            memory::desc({m, k}, input, layout),
            memory::desc({k, n}, input, layout),
            memory::desc({m, n}, output, layout), attr);
        op = matmul(desc);
        scratch = memory(desc.scratchpad_desc(), cpu);
    }
};
}

extern "C" Product *prepare(int m, int k, int n, int format, const char **name, size_t *scratch) {
    try {
        if (format < 0 || format > 3)
            return nullptr;
        auto p = std::make_unique<Product>(m, k, n, format);
        *name = p->desc.impl_info_str();
        *scratch = p->desc.scratchpad_desc().get_size();
        return p.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void release_product(Product *p) { delete p; }

extern "C" int contract(Product *p, void *u, void *x, void *out) {
    try {
        auto &d = p->desc;
        auto a = memory(d.src_desc(), p->cpu, u);
        auto b = memory(d.weights_desc(), p->cpu, x);
        auto c = memory(d.dst_desc(), p->cpu, out);
        p->op.execute(p->queue, {{DNNL_ARG_SRC, a}, {DNNL_ARG_WEIGHTS, b}, {DNNL_ARG_DST, c},
                                 {DNNL_ARG_SCRATCHPAD, p->scratch}});
        p->queue.wait();
        return 0;
    } catch (...) {
        return -1;
    }
}
