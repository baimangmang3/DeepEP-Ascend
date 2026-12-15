"""CPU checks for the private BS96 decode layout. No CANN runtime required."""

import pytest

torch = pytest.importorskip("torch")
from deep_ep_experimental.megamoe import pod_mlg


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("width", [16, 32])
def test_mlg_physical_layout(first, width):
    # Compare by indexing the original ND rows, independently of the packer's reshapes.
    e, n, k = 2, 512, 128
    g = torch.Generator().manual_seed(7)
    w = torch.randint(256, (e, n, k * width // 32), dtype=torch.uint8, generator=g)
    s = torch.randint(249, (e, n, k // 64, 2), dtype=torch.uint8, generator=g)
    s[0, 0, 0] = 255
    w0, s0 = w.clone(), s.clone()
    a, b = pod_mlg.pack_blocks(w, s, first, width)
    assert a.is_contiguous() and b.is_contiguous()
    assert tuple(a.shape) == (2, 2, 4, 256, width)
    assert tuple(b.shape) == (2, 2, 2, 256)
    for tile in range(2):
        rows = torch.arange(256)
        if first:
            rows = (rows // 128) * 256 + tile * 128 + rows % 128
        else:
            rows += tile * 256
        for stripe in range(4):
            assert torch.equal(a[:, tile, stripe], w[:, rows, stripe * width:(stripe + 1) * width])
        for pair in range(2):
            expected = s[:, rows, pair].long()
            if width == 16:
                expected = (expected + 6).clamp(max=255)
            assert torch.equal(b[:, tile, pair].view(torch.uint8).reshape(e, 256, 2), expected.byte())
    assert torch.equal(w, w0) and torch.equal(s, s0)


def test_invalid_fp4_exponent():
    with pytest.raises(ValueError, match="exponent"):
        pod_mlg.pack_blocks(torch.zeros((1, 256, 32), dtype=torch.uint8),
                            torch.full((1, 256, 1, 2), 249, dtype=torch.uint8), False, 16)


def test_mlg_is_explicit(monkeypatch):
    monkeypatch.delenv("DEEPEP_MEGAMOE_POD_MLG", raising=False)
    assert not pod_mlg.enabled()
    monkeypatch.setenv("DEEPEP_MEGAMOE_POD_MLG", "1")
    assert pod_mlg.enabled()
