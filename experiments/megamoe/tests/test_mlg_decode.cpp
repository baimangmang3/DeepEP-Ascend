// Host-only regression test. Build against the CANN headers as documented in README.md.
#include <cassert>
#include <cstdint>
#include <initializer_list>

#include "../csrc/kernels/mega_moe/quantized/common/mega_moe_peermem.hpp"

#ifdef NDEBUG
#error "The MLG policy test requires assertions"
#endif

namespace opt = MegaMoeOptimizedImpl;
using Tiling = MegaMoeOptimized::MegaMoeOptimizedTilingData;

int main()
{
    Tiling t{};
    t.epWorldSize = 64;
    t.moeExpertPerRank = 9;
    t.aicNum = 32;
    t.blockAivNum = 64;
    t.h = 7168;
    t.hiddenDim = 6144;
    t.topK = 8;
    t.sharedExpertNum = 1;
    t.groupedMatmulMode = opt::GROUPED_MATMUL_MODE_A8W4;
    t.topoType = opt::TOPO_TYPE_MTE;

    // Include partial vectors, all previously supported sizes and graph padding.
    for (uint32_t cap : {1U, 23U, 24U, 95U, 96U, 128U, 255U, 256U, 257U, 1024U, 3072U, 3073U, 4096U}) {
        t.numMaxTokensPerRank = cap;
        for (uint32_t bs = 0; bs <= cap + 1; ++bs) {
            t.bs = bs;
            assert(opt::UseMlgPeerWindow(&t));
            assert(opt::SelectMlgDecode(&t) == (bs > 0 && bs <= cap && bs <= 256));
            if (opt::SelectMlgDecode(&t)) {
                assert(bs * t.topK - 1 <= 0x7ffU);
            }
        }
    }
    // N128 covers exactly 24 non-overlapping slices of a 3072-column
    // shared projection, including the corresponding four SF bytes per slice.
    for (uint32_t bs : {1U, 93U, 96U, 104U, 256U, 257U, 4096U}) {
        t.bs = bs;
        t.mlgDecodeEnabled = opt::SelectMlgDecode(&t);
        t.clampLimit = -7.0f;
        t.topkWeightsPrefetch = 1U;
        auto width = opt::SharedActivationColumns(&t);
        assert(width == (bs <= 256U ? 128U : 256U));
        assert(3072U % width == 0U && 3072U / width <= t.aicNum);
        assert((3072U / width) * (width / 32U) == 96U);
        t.clampLimit = 7.0f;
        assert(opt::SharedActivationColumns(&t) == 256U);
        t.clampLimit = -7.0f;
        t.topkWeightsPrefetch = 0U;
        assert(opt::SharedActivationColumns(&t) == 256U);
    }
    t.mlgDecodeEnabled = 0U;
    t.bs = 48;
    t.numMaxTokensPerRank = 1024;
    auto reject = [t](auto field, auto value) {
        Tiling other = t;
        other.*field = value;
        assert(!opt::SelectMlgDecode(&other));
    };
    for (uint32_t ep : {8U, 16U, 32U, 128U}) {
        reject(&Tiling::epWorldSize, ep);
    }
    reject(&Tiling::moeExpertPerRank, 8);
    reject(&Tiling::aicNum, 24);
    reject(&Tiling::blockAivNum, 32);
    reject(&Tiling::h, 5120);
    reject(&Tiling::hiddenDim, 4608);
    reject(&Tiling::topK, 0);
    reject(&Tiling::topK, 6);
    reject(&Tiling::sharedExpertNum, 0);
    reject(&Tiling::variableTokenCounts, 1);
    reject(&Tiling::topoType, opt::TOPO_TYPE_MTE + 1);
    reject(&Tiling::groupedMatmulMode, opt::GROUPED_MATMUL_MODE_GENERAL);
    reject(&Tiling::groupedMatmulMode, opt::GROUPED_MATMUL_MODE_A4W4);
    reject(&Tiling::groupedMatmulMode, opt::GROUPED_MATMUL_MODE_A8W8_NZ);
}
