// Copyright (c) 2026, Lu Lu
#ifndef DEEPEP_OPTIMIZED_MEGA_MOE_GMM1_ASYNC_COMPLETION_HPP
#define DEEPEP_OPTIMIZED_MEGA_MOE_GMM1_ASYNC_COMPLETION_HPP
#include <c_api/asc_simd.h>

namespace MegaMoeOptimizedImpl {
// AIC<->AIV1专用两槽完成通道，不与AIV0权重通道(4..11)共享。
// The two sequence credits also own two disjoint BF16 gate/up pairs.
// Slots are indexed by the per-core issue sequence, never by expert ID.
struct RoutedG1Ub {
    static constexpr uint32_t Rows = 96U;
    static constexpr uint32_t Cols = 128U;
    static constexpr uint32_t PlaneBytes = Rows * Cols * 2U;
    static constexpr uint32_t SlotBytes = 2U * PlaneBytes;
    static constexpr uint32_t Gm = ~0U;

    __aicore__ static inline uint32_t Base(uint32_t sequence)
    {
        return (sequence & 1U) * SlotBytes;
    }
    __aicore__ static inline bool Direct(bool enabled, uint32_t m, uint32_t n)
    {
        return enabled && m != 0U && m <= Rows && n == Cols;
    }
};

struct Gmm1AsyncCompletion {
    static constexpr unsigned STAGES = 2;
    static constexpr unsigned FULL = 12;
    static constexpr unsigned EMPTY = 14;
    static constexpr unsigned AIV1 = 16;

    __aicore__ static inline void InitConsumer()
    {
        for (unsigned i = 0; i < STAGES; ++i) asc_sync_intra_arrive(PIPE_MTE3, AIV1 | (EMPTY + i));
    }
    __aicore__ static inline void AcquireProducer(unsigned sequence)
    {
        // 等待排在FIX队列，不阻塞Scalar；必须在当前tile的FIX写出之前。
        asc_sync_intra_wait(PIPE_FIX, AIV1 | (EMPTY + sequence % STAGES));
    }
    __aicore__ static inline void PublishCompleted(unsigned sequence)
    {
        // FIX full covers both halves, whether the destination is UB or GM.
        asc_sync_intra_arrive(PIPE_FIX, AIV1 | (FULL + sequence % STAGES));
    }
    __aicore__ static inline void WaitConsumer(unsigned sequence)
    {
        // The MTE2 -> V edge also orders direct UB consumption after FIX full.
        asc_sync_intra_wait(PIPE_MTE2, FULL + sequence % STAGES);
    }
    __aicore__ static inline void ReleaseConsumer(unsigned sequence)
    {
        asc_sync_intra_arrive(PIPE_MTE3, AIV1 | (EMPTY + sequence % STAGES));
    }
    __aicore__ static inline void DrainProducer()
    {
        // 消耗两槽最终credit，包含从未使用的槽；不得遗留到下次kernel调用。
        for (unsigned i = 0; i < STAGES; ++i) asc_sync_intra_wait(PIPE_FIX, AIV1 | (EMPTY + i));
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(0);
    }
};
}  // namespace MegaMoeOptimizedImpl
#endif
