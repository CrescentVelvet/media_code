"""Check HD tile routing and the existing subgroup bitonic order on CPU."""
from random import Random


def check():
    rng = Random(9050)
    counts = [0, 1, 128, 129, 256, 257, 4096, 4097]
    counts += [rng.randrange(450) for _ in range(42*42-len(counts))]
    groups = [range(i, min(i+7, len(counts))) for i in range(0, len(counts), 7)]
    for _ in range(64):
        rng.shuffle(groups)
        scratch = [None] * (2*len(counts))
        for mid in (True, False):
            offset = 0 if mid else len(counts)
            for tiles in groups:
                for i in tiles:
                    if counts[i] > 128 and (counts[i] <= 256) == mid:
                        assert scratch[offset] is None
                        scratch[offset] = i
                        offset += 1
        assert sorted(i for i in scratch if i is not None) == [i for i, n in enumerate(counts) if n > 128]

    for length in range(129, 257):
        for depth_levels in (1, 8, 4096):
            for bits in (17, 18):
                items = [(rng.randrange(depth_levels) << 20) | (i << (20-bits)) | rng.randrange(4)
                         for i in rng.sample(range(1 << bits), length)]
                values = items + [0xffffffff] * (256-length)
                for k in (2, 4, 8, 16, 32, 64, 128, 256):
                    j = k >> 1
                    while j:
                        values = [(min if bool(i & k) == bool(i & j) else max)(x, values[i ^ j])
                                  for i, x in enumerate(values)]
                        j >>= 1
                assert values[:length] == sorted(items)


if __name__ == '__main__':
    check()
    print('64 tile lists and 768 full-key comparisons passed')
