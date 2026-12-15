// Fixed MLG decode plan. The DeepEP runtime owns and synchronizes the SHMEM window.
#include <torch/extension.h>
#include <acl/acl.h>
#include <cmath>
#include "shmem.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "kernels/mega_moe/pod_mlg/launch.hpp"
#include "kernels/mega_moe/pod_mlg/mega_moe_timer.hpp"
#include "kernels/mega_moe/pod_mlg/layout/mega_moe.hpp"

namespace deepep_mlg::mega_moe {
using torch::Tensor;
using Optional = c10::optional<Tensor>;
constexpr layout::Workspace ws{{64, 576, 1, 96, 8, 7168, 3072}};
constexpr int64_t trace_size = MlgAscendTimer::TOTAL_BUFFER_SIZE;

class Plan {
    uint8_t* window_;
    uint32_t rank_;
    Tensor offsets_;
public:
    Plan(const Tensor& example, uint64_t address, int64_t capacity, uint32_t rank)
        : window_(reinterpret_cast<uint8_t*>(address)), rank_(rank) {
        TORCH_CHECK(window_ && capacity >= static_cast<int64_t>(ws.num_aligned_bytes) &&
                    example.device().type() == c10::DeviceType::PrivateUse1, "Invalid MLG SHMEM window");
        TORCH_CHECK(aclshmem_n_pes() == 64 && rank < 64 && aclshmem_my_pe() == static_cast<int>(rank),
                    "MLG requires EP64 with matching SHMEM rank order");
        auto host = torch::empty({64}, torch::dtype(torch::kInt64).device(torch::kCPU));
        for (int pe = 0; pe < 64; ++pe) {
            auto* remote = aclshmem_ptr(window_, pe);
            TORCH_CHECK(remote, "Missing SHMEM mapping for rank ", pe);
            host.data_ptr<int64_t>()[pe] = reinterpret_cast<int64_t>(remote) - reinterpret_cast<int64_t>(window_);
        }
        offsets_ = host.to(example.device());
        TORCH_CHECK(aclrtMemset(window_, ws.num_aligned_bytes, 0, ws.num_aligned_bytes) == ACL_SUCCESS,
                    "MLG control initialization failed");
        const auto bytes = 2 * ws.combine_bank_elems * sizeof(uint16_t);
        TORCH_CHECK(aclrtMemset(window_ + ws.combine_input.offset, bytes, 0xff, bytes) == ACL_SUCCESS,
                    "MLG sentinel initialization failed");
    }

    std::vector<Tensor> inputs() const {
        const auto options = offsets_.options();
        return {
            torch::from_blob(window_ + ws.input.acts.data.offset, {96, 7168}, options.dtype(torch::kFloat8_e4m3fn)),
            torch::from_blob(window_ + ws.input.acts.sf.offset, {96, 224}, options.dtype(torch::kFloat8_e8m0fnu)),
            torch::from_blob(window_ + ws.input.topk_idx.offset, {96, 8}, options.dtype(torch::kInt32)),
            torch::from_blob(window_ + ws.input.topk_weights.offset, {96, 8}, options.dtype(torch::kFloat32))
        };
    }

    void forward(const Tensor& y, const std::vector<Tensor>& w, const Optional& stats,
                 float clamp, const Optional& timer) const {
        TORCH_CHECK(w.size() == 8 && std::isfinite(clamp) && clamp > 0, "Invalid MLG parameters");
        auto stream = c10_npu::getCurrentNPUStream();
        auto check = [&](const Tensor& t, torch::ScalarType dtype, at::IntArrayRef shape) {
            TORCH_CHECK(t.device() == offsets_.device() && t.is_contiguous() &&
                        t.scalar_type() == dtype && t.sizes() == shape, "Invalid MLG tensor ", t.sizes());
            c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(), stream);
        };
        check(y, torch::kBFloat16, {96, 7168});
        if (stats) check(*stats, torch::kInt32, {9});
#ifndef DEEPEP_MEGAMOE_TIMER
        TORCH_CHECK(!timer, "Build with DEEPEP_MEGAMOE_TIMER=ON to trace MLG");
#endif
        if (timer) check(*timer, torch::kInt64, {trace_size});
        for (int i = 0; i < 4; ++i) {
            int e = i < 2 ? 9 : 1, n = i % 2 ? 7168 : 6144, k = i % 2 ? 3072 : 7168;
            check(w[i], torch::kUInt8, {e, n / 256, k / 32, 256, i < 2 ? 16 : 32});
            check(w[i+4], torch::kInt16, {e, n / 256, k / 64, 256});
        }
        Launch p{reinterpret_cast<int64_t>(window_), rank_, offsets_.data_ptr<int64_t>(),
                 static_cast<uint8_t*>(y.data_ptr()), w[0].data_ptr<uint8_t>(), w[1].data_ptr<uint8_t>(),
                 w[2].data_ptr<uint8_t>(), w[3].data_ptr<uint8_t>(), w[4].data_ptr<int16_t>(),
                 w[5].data_ptr<int16_t>(), w[6].data_ptr<int16_t>(), w[7].data_ptr<int16_t>(),
                 stats ? stats->data_ptr<int32_t>() : nullptr, timer ? timer->data_ptr<int64_t>() : nullptr, clamp};
        launch_mlg(p, stream.stream());
    }
};
} // namespace deepep_mlg::mega_moe

void bind_pod_mlg(pybind11::module_& m) {
    using namespace deepep_mlg::mega_moe;
    m.attr("pod_mlg_bytes") = static_cast<int64_t>(ws.num_aligned_bytes);
    m.attr("pod_mlg_timer_numel") = trace_size;
    pybind11::class_<Plan>(m, "PodMlgPlan")
        .def(pybind11::init<const torch::Tensor&, uint64_t, int64_t, uint32_t>())
        .def("inputs", &Plan::inputs)
        .def("forward", &Plan::forward);
}
