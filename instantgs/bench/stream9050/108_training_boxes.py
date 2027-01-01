"""Read face rectangles for the training RGB only. Never use held-out boxes."""
import argparse
import hashlib
import json
from pathlib import Path
from plan_trials import CASES


def read_pixels(file):
    start = 20 + 40*108
    return file.read_bytes()[start:start+40*336*336*3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Adam44 root')
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    data = {}
    for case in CASES:
        old = args.source/case/'G'
        rgb = read_pixels(args.root/case/'input.bin')
        if (len(rgb) != 40*336*336*3 or read_pixels(old/'input.bin') != rgb or
                json.loads((old/'front.json').read_bytes())['igsFrames'] != list(range(40))):
            raise ValueError(f'{case} training frames changed')
        lines = (old/'face_weights.txt').read_text().splitlines()
        boxes = [list(map(float, s.split())) for s in lines[1:]]
        if (len(boxes) != 40 or int(lines[0].split()[0]) != 40 or
                any(len(r) != 4 or any(not 0 <= t <= 1 for t in r) for r in boxes)):
            raise ValueError(f'{case} invalid boxes')
        data[case] = dict(rgb=hashlib.sha256(rgb).hexdigest(), boxes=boxes)
    dest = Path(__file__).with_name('face_schedule')/'train_boxes.json'
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(data, indent=1)+'\n', encoding='utf8', newline='\n')


if __name__ == '__main__':
    main()
