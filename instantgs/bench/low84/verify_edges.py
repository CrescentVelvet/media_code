"""Check 84px partial tile boundaries and the paired-lane gradient tree."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'replay9050'))
from verify_reduction import reduce_scatter


def main():
    side = 84
    count = (side+7)//8
    tiles = np.arange(count**2)[:, None, None]
    ids = np.arange(32)
    mirrored = np.array([int(f'{i:05b}'[::-1], 2) for i in ids])
    rng = np.random.default_rng(84)
    gradients = rng.normal(size=(side, side, 9)).astype('f4')
    # Poison padded pixels. Any unmasked read invalidates the entire reduction.
    padded = np.full((count*8, count*8, 9), np.nan, dtype='f4')
    padded[:side, :side] = gradients
    for lane in (ids, mirrored):
        x = 8*(tiles % count) + lane % 8
        y = 8*(tiles // count) + lane // 8 + np.array([0, 4])[:, None]
        valid = (x < side) & (y < side)
        pixel = y*side + x
        np.testing.assert_array_equal(np.sort(pixel[valid]), np.arange(side**2))
        sizes, freq = np.unique(valid.sum(axis=(1, 2)), return_counts=True)
        assert dict(zip(sizes, freq)) == {16: 1, 32: 20, 64: 100}
        values = np.where(valid[..., None], padded[y, x], np.float32(0))
        # reduce_scatter expects logical lane order and simulates the mapping.
        values = values.sum(axis=1)[:, np.argsort(lane)]
        actual = reduce_scatter(values, lane, fold=lane is mirrored)
        assert np.isfinite(actual).all()
        if lane is ids:
            reference = actual
        else:
            np.testing.assert_array_equal(actual, reference)
    print('84x84: 7056 pixels exactly once, 21 partial tiles, 9 gradients matched')


if __name__ == '__main__':
    main()
