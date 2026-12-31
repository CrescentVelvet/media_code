"""Reference check of the 32-lane FP32 shuffle trees in igs_train.comp."""
import numpy as np


def reduce_scatter(values, permutation, fold=False, linear=False):
    """Simulate physical lanes with logical masks and simultaneous peer reads."""
    logical = np.array(permutation)
    inv = np.argsort(logical)
    if not np.array_equal(logical[inv], np.arange(32)):
        raise ValueError('not a lane permutation')
    samples = values if linear else values[:, logical]
    fields, yy = samples[:, :, :8], samples[:, :, 8]
    for d in (16, 8, 4, 2, 1):
        peer = np.arange(32) ^ inv[d]
        np.testing.assert_array_equal(logical[peer], logical ^ d)
        if d >= 4:
            lo, hi = np.split(fields, 2, axis=2)
            bit = (logical & d).astype(bool)[None, :, None]
            fields = np.where(bit, hi, lo) + np.where(bit, lo, hi)[:, peer]
        else:
            if d == 1 and fold:
                fields = np.where((logical & 2)[None, :, None], yy[:, :, None], fields)
            fields = fields + fields[:, peer]
        yy = yy + yy[:, peer]
    out = fields[:, inv[::4], 0]
    tail = fields[:, inv[2], 0] if fold else yy[:, inv[0]]
    return np.column_stack((out, tail))


def main():
    rng = np.random.default_rng(9050)
    values = rng.standard_normal((4096, 32, 9), dtype=np.float32)
    values *= rng.random((4096, 32, 1)) < rng.random((4096, 1, 1))
    ids = np.arange(32)
    reference = values.copy()
    for d in (16, 8, 4, 2, 1):
        reference = reference + reference[:, ids ^ d]
    reference = reference[:, 0, :]
    mirrored = [int(f'{i:05b}'[::-1], 2) for i in ids]
    rotated = (ids % 8)*4 + ids//8
    for mapping, fold in [(ids, False), (rotated, False), (mirrored, False), (mirrored, True)]:
        np.testing.assert_array_equal(reduce_scatter(values, mapping, fold), reference)
    # GPU-29 deliberately changes the addition order, compare against a
    # double-precision sum using the forward error bound for a five-level tree.
    exact = values.astype(np.float64).sum(axis=1)
    bound = 5*np.finfo(np.float32).eps*np.abs(values.astype(np.float64)).sum(axis=1)
    if np.any(np.abs(reduce_scatter(values, rotated, linear=True)-exact) > bound):
        raise ValueError('linear sum exceeds FP32 error bound')
    print('4096 masked groups x 9 channels, four exact trees and one bounded tree passed')


if __name__ == '__main__':
    main()
