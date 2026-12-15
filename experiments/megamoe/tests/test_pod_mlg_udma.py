"""Reference checks for the SHMEM QP owner and reverse-row directory."""
from itertools import accumulate
from math import gcd
from random import Random


def exercise(counts):
    # Each expert sees at most BS96 rows from one peer for distinct TopK IDs.
    prefix = list(accumulate(counts))
    size = prefix[-1]
    if size == 0:
        return
    nonempty = sum(c != 0 for c in counts)
    stride = (size + nonempty - 1) // nonempty if nonempty > 1 else 1
    while gcd(stride, size) != 1:
        stride += 1
    sources = [(peer, j * 8 + (peer & 7)) for peer, count in enumerate(counts) for j in range(count)]
    physical = [sources[i * stride % size] for i in range(size)]
    compact = size <= 256
    received = []
    blocks = (size + 255) // 256
    tiles = (size + 15) // 16
    start = 0
    for block in range(blocks):
        length = min(size - start, 16 * (tiles // blocks + int(block < tiles % blocks)))
        directory = [None] * length
        for row in range(length):
            pe, dst = physical[start + row]
            slot = row * stride % size if compact else row
            assert directory[slot] is None
            directory[slot] = ((row if compact else pe) << 24) | dst
        for core in range(32):
            for pe in (core, core + 32):
                begin = prefix[pe - 1] if compact and pe else 0
                end = prefix[pe] if compact else length
                for i in range(begin, end):
                    tag = directory[i]
                    if not compact and tag >> 24 != pe:
                        continue
                    row = tag >> 24 if compact else i
                    assert physical[start + row] == (pe, tag & 0xFFFFFF)
                    received.append(start + row)
        start += length
    assert sorted(received) == list(range(size))


def test_balanced_mlg():
    for expert in range(9):
        counts = [sum((12 * pe + i) % 9 == expert for i in range(12)) for pe in range(64)]
        assert sum(counts) in (85, 86)
        exercise(counts)


def test_qp_ownership_and_block_boundaries():
    for size in (0, 1, 32, 96, 127, 128, 129, 255, 256, 257, 511, 512, 513, 6144):
        exercise([min(96, max(size - pe * 96, 0)) for pe in range(64)])
    rng = Random(321)
    for _ in range(50):
        exercise([rng.randint(0, rng.choice([0, 3, 12, 96])) for _ in range(64)])
