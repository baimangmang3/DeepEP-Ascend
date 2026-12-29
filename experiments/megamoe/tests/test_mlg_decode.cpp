// Host-only regression test. Build against the CANN headers as documented in README.md.
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include <utility>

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
            assert(opt::SelectMlgDecode(&t) == (bs > 0 && bs <= cap && bs <= 1024));
        }
    }
    t.bs = 48;
    t.numMaxTokensPerRank = 1024;
    auto reject = [t](auto field, auto value) {
        Tiling other = t;
        other.*field = value;
        assert(!opt::SelectMlgDecode(&other));
    };
    for (uint32_t ep : {128U}) {
        reject(&Tiling::epWorldSize, ep);
    }
    reject(&Tiling::topkWeightsPrefetch, 1U);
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

    // The routed GMM1 MLG optimization is a separate, generic Wave entry.
    // It covers the four runtime EP layouts through BS 1024 and retains the
    // existing shape and fixed-routing safeguards.
    for (auto [ep, localExperts] : {std::pair<uint32_t, uint32_t>{8U, 72U},
                                   {16U, 36U}, {32U, 18U}, {64U, 9U}}) {
        t.epWorldSize = ep;
        t.moeExpertPerRank = localExperts;
        t.bs = 1024U;
        assert(opt::UseMlgG1Wave(&t));
        t.bs = 1025U;
        assert(!opt::UseMlgG1Wave(&t));
    }
    t.epWorldSize = 8U;
    t.moeExpertPerRank = 72U;
    t.bs = 1024U;
    auto rejectG1 = [t](auto field, auto value) {
        Tiling other = t;
        other.*field = value;
        assert(!opt::UseMlgG1Wave(&other));
    };
    rejectG1(&Tiling::variableTokenCounts, 1U);
    rejectG1(&Tiling::topkWeightsPrefetch, 1U);
    rejectG1(&Tiling::h, 5120U);

    for (auto [ep, localExperts] : {std::pair<uint32_t, uint32_t>{8U, 72U},
                                   {16U, 36U}, {32U, 18U}, {64U, 9U}}) {
        t.epWorldSize = ep;
        t.moeExpertPerRank = localExperts;
        t.numMaxTokensPerRank = 1024U;
        t.bs = 1024U;
        assert(opt::UseMlgPeerWindow(&t));
        assert(opt::SelectMlgDecode(&t));
        t.bs = 1025U;
        assert(!opt::SelectMlgDecode(&t));
    }
}
