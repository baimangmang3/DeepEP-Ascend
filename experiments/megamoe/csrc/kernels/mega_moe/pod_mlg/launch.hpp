#pragma once
#include <cstdint>

namespace deepep_mlg::mega_moe {
struct Launch {
    int64_t base;
    uint32_t rank;
    int64_t* offsets;
    uint8_t* out;
    const uint8_t *w1, *w2, *sw1, *sw2;
    const int16_t *s1, *s2, *ss1, *ss2;
    int32_t* stats;
    int64_t* timer;
    float clamp;
};
void launch_mlg(const Launch& p, void* stream);
} // namespace deepep_mlg::mega_moe
