"""Check exact before/after SH3 rows, and locate localized errors in 004."""
from pathlib import Path
import argparse
import json
import numpy as np


def vertices(folder):
    data = (folder/'scene.ply').read_bytes().split(b'end_header\n', 1)[1]
    return np.frombuffer(data, '<f4').reshape(-1, 62)


def verify(root, run):
    dest = root/run
    raw = root/(run+'Raw')
    before, after = vertices(raw), vertices(dest)
    t = json.loads((dest/'training.json').read_bytes())
    assert (dest/'ok').read_bytes() == (raw/'ok').read_bytes()
    assert t['numSplats'] == len(after)
    if run == 'G':
        # Bytewise subsequence, including rotation and all higher SH.
        assert len(before)-len(after) == t['floatersRemoved']
        k = 0
        for row in before.view('V248').ravel():
            if k < len(after) and row == after.view('V248')[k, 0]:
                k += 1
        assert k == len(after)
    if run == 'H':
        np.testing.assert_array_equal(before[:, :55], after[:, :55])
        np.testing.assert_array_equal(before[:, 58:], after[:, 58:])
        mask = (before[:, 55:58] != after[:, 55:58]).any(1)
        assert mask.sum() == t['scaleLimited']
        # cameras.json rounds camera coordinates. Use the original float32 centres.
        cams = np.fromfile(dest/'input.bin', '<f4', count=40*27, offset=20).reshape(40, 27)
        eyes = cams[:, :16].reshape(-1, 4, 4)[:, :3, 3]
        distance = np.full(len(before), np.inf)
        for eye in eyes:
            distance = np.minimum(distance, np.linalg.norm(before[:, :3]-eye, axis=1))
        expect = np.minimum(before[:, 55:58], np.log(.04*distance[:, None]))
        np.testing.assert_allclose(expect, after[:, 55:58], atol=2e-5)
    # Count pixels changed by >2/255 on average in the 8-bit previews.
    from PIL import Image
    changed = improved = degraded = 0
    for i in range(40, 45):
        def preview(path):
            return np.array(Image.open(path/f'view_{i}.png'), dtype=float)
        mask = np.abs(preview(raw)-preview(dest)).mean(2) > 2
        diff = np.load(raw/f'mse_{i}.npy') - np.load(dest/f'mse_{i}.npy')
        changed += mask.sum()
        improved += (diff[mask]>0).sum()
        degraded += (diff[mask]<0).sum()
    print(root.name, run, 'pixels changed / improved / degraded', changed, improved, degraded)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    root = p.parse_args().root
    for case in ['004', '034', '037']:
        for run in ['G', 'H']:
            verify(root/case, run)
    diff = np.load(root/'004/A1/mse_44.npy')-np.load(root/'004/D1/mse_44.npy')
    print('004/279 delta SSE: total, top 42 rows, face, right strip',
          diff.sum(), diff[:42].sum(), diff[60:110, 126:162].sum(), diff[:, 202:].sum())


if __name__ == '__main__':
    main()
