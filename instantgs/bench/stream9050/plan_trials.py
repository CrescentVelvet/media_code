"""Print test recipes for the isolated replay harness. Does not launch the camera."""
import sys

OPTIONS = '_IM01_IM02_GPU02_GPU03_GPU04_GPU05_GPU06_VEC2_GPU07_PRIME_LEAD_ENC_CV22_ANG04_GPU10_GPU14_GPU30_GPU34_GPU38_GPU41_GPU42_GPU45_GPU47'
CASES = ('004', '034', '037')
TRIALS = {
    'B': (900, ''),
    'A': (720, ''),
    'O': (720, '_ONLINE'),
    'X': (720, '_ONLINE_REBASE'),
    'F': (720, '_ONLINE_REBASE_INJECT'),
    'J': (600, '_ONLINE_REBASE_INJECT'),
    'P': (600, '_SIGHT'),
    'Q': (600, '_ONLINE_REBASE_INJECT_SIGHT'),
    'R': (600, '_ONLINE_REBASE_INJECT_SESSION'),
}


def spec(tag, case):
    steps, extra = TRIALS[tag]
    if case not in CASES:
        raise ValueError(case)
    return f'Q{steps}{OPTIONS}{extra}_DUMP_INPUT_CASE{case}'


if __name__ == '__main__':
    for trial in sys.argv[1:] or TRIALS:
        for scene in CASES:
            print(trial, scene, spec(trial, scene))
