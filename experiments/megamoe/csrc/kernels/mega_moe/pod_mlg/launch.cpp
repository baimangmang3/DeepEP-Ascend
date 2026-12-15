// DeepEP launcher for the POD MLG decode schedule. No JIT or HCCL communicator.
#include "launch.hpp"
#define DEEPEP_MLG_SOFT_CLAMP 1
#include "mega_moe.hpp"

namespace deepep_mlg::mega_moe {
template <bool Trace>
static void launch(const Launch& p, void* stream) {
    const layout::Weights weights{
        {p.w1, p.s1}, {p.w2, p.s2}, {p.sw1, p.ss1}, {p.sw2, p.ss2}};
    const layout::SymBuffer window{p.base, p.rank, p.offsets};
    deepep_mlg_kernel<64, 576, 1, 96, 8, 7168, 3072, true, 0, bfloat16_t, false, Trace>
        <<<32, 0, stream>>>(reinterpret_cast<bfloat16_t*>(p.out), p.stats, weights, 96, p.clamp,
                            window, nullptr, 0.0f, p.timer);
}

__attribute__((visibility("default"))) void launch_mlg(const Launch& p, void* stream) {
#ifdef DEEPEP_MEGAMOE_TIMER
    if (p.timer) return launch<true>(p, stream);
#endif
    launch<false>(p, stream);
}
} // namespace deepep_mlg::mega_moe
