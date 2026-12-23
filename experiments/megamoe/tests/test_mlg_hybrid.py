"""Host-only MLG admission, caching and numerical contract checks."""
from types import SimpleNamespace

import numpy as np
import pytest

from deep_ep_experimental.megamoe import api, backend, benchmark, golden, ll_weights, reference
from deep_ep_experimental.megamoe.mlg_inference import ExpertLayout, chunk_sizes


def config():
    return dict(model=dict(num_experts=576, hidden=7168, intermediate_hidden=3072, num_topk=8,
                           num_shared_experts=1), activation="swiglu_soft_clamp", activation_clamp=7.0,
                seed=1234, routed_mode="a8w4", route_weight_before_quant=True)


@pytest.mark.parametrize("world", [8, 16, 32, 64, 128])
def test_grid_and_capacity(world, monkeypatch):
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "auto")
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "dedicated")
    monkeypatch.setattr(backend, "_board_supports_udma", lambda: True)
    monkeypatch.setattr(api, "_extension", lambda: SimpleNamespace(ll_device_supported=lambda: True))
    layout = ExpertLayout(world)
    assert len(set(layout.physical_ids())) == 576
    assert layout.physical_experts == (640 if world == 128 else 576)
    policy = config()
    policy["model"]["num_experts"] = layout.physical_experts
    for mode in ("fp8xfp4", "fp8xfp8"):
        assert backend.mte_config_supported(world, layout.physical_experts, 4096, 8, 7168, 3072, mode, 1)
        assert backend.mlg_ll_shape(world, layout.physical_experts, 8, 7168, 3072, 1, mode) == (
            world <= 64 and mode == "fp8xfp4"
        )
    for capacity in (96, 256, 1024, 1025, 4096):
        assert benchmark._needs_hccl(policy, world, 8, capacity) == (8 < world <= 64 and capacity <= 1024)
    assert not benchmark._needs_hccl(dict(policy, route_weight_before_quant=False), world, 8, 256)
    assert not benchmark._needs_hccl(dict(policy, rms_eps=1e-6), world, 8, 256)
    assert chunk_sizes(4096, 256) == (256,) * 16
    assert chunk_sizes(104, 4096) == (104,)
    assert golden.contract(policy, world, 96, "fp8", "balanced", 0)["numerical_contract"] == "mlg_bf16_before_route_v1"


def test_mlg_cache_uses_layer_owner(monkeypatch):
    buf = SimpleNamespace(_agreed_ll=True)
    a, b = SimpleNamespace(), SimpleNamespace()
    monkeypatch.setattr(ll_weights, "streams", lambda owner, *args: owner)
    for owner in (a, b, a):
        assert api.SymmBuffer._ll_streams(buf, True, (), (), False, True, owner) is owner
    assert api.SymmBuffer._ll_streams(buf, True, (), (), False, True) is buf


@pytest.mark.parametrize("shared", [True, False])
def test_bf16_round_precedes_route_scale(monkeypatch, shared):
    rng = np.random.default_rng(1234)
    x = rng.standard_normal((7, 64)).astype(np.float32)
    a = rng.standard_normal((128, 64)).astype(np.float32)
    b = np.eye(64, dtype=np.float32)
    weight = None if shared else np.linspace(0.17, 0.97, 7, dtype=np.float32)
    gate, up = np.split(reference.bf16(x @ a.T), 2, axis=-1)
    gate, up = 7 * np.tanh(gate / 7), 7 * np.tanh(up / 7)
    value = gate / (1 + np.exp(-gate)) * up
    expected = reference.bf16(value)
    if weight is not None:
        expected *= weight[:, None]
        assert np.any(expected != reference.bf16(value * weight[:, None]))
    original = reference.quantize_deepgemm
    seen = []
    def capture(tensor, **kwargs):
        seen.append(tensor.copy())
        return original(tensor, **kwargs)
    monkeypatch.setattr(reference, "quantize_deepgemm", capture)
    reference.expert_forward(x, a, b, route_weight=weight, route_weight_before_quant=True, activation_clamp=7,
                             soft_clamp=True, shared=shared, mlg_round=True)
    np.testing.assert_array_equal(seen[0], expected)
