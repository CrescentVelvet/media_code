"""Check subgroup sort prefixes, one-based last hits and branched termination."""
import random


def check():
    rng = random.Random(9050)
    for count in range(1, 257):
        for z in (1, 4096):
            keys = [(rng.randrange(z) << 20) | (i << 3) | rng.randrange(8)
                    for i in rng.sample(range(120000), count)]
            v = keys + [0xffffffff]*(256-count)
            for size in (2, 4, 8, 16, 32, 64, 128, 256):
                if size > 32 and count <= size//2:
                    break
                j = size//2
                while j:
                    v = [(min if bool(i & size) == bool(i & j) else max)(x, v[i ^ j])
                         for i, x in enumerate(v)]
                    j //= 2
            assert v[:count] == sorted(keys)
    for _ in range(4096):
        count = rng.randrange(0, 1025)
        last = end = 0
        trans = 1.
        for base in range(0, count, 32):
            bits = 0
            for j in range(base, min(count, base+32)):
                alpha = rng.random() if rng.randrange(16) == 0 else 0.
                if trans >= .002 and alpha >= .003:
                    bits |= 1 << (j-base)
                    trans *= 1.-alpha
                    last = j+1
            if bits:
                end = base+bits.bit_length()
            assert last == end
    print('512 full-key prefix sorts and 4096 last-hit sequences passed')


if __name__ == '__main__':
    check()
