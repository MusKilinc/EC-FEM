"""Compare numerical outputs against the archived study. Timings are machine-specific."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent / 'reproduction' / 'results'


def compare(folder):
    count = 0
    for source in sorted(BASE.glob('*.csv')):
        if source.name in ('timing_r7.csv', 'timing_trials_r7.csv', 'accuracy_targets_r7.csv'):
            continue
        expected, actual = [pd.read_csv(path) for path in (source, folder/source.name)]
        if source.name == 'convergence.csv':
            keys = ['case','method','subdivisions']
            expected, actual = [df.sort_values(keys).reset_index(drop=True).drop(columns=['build_s','solve_s'])
                                for df in (expected, actual)]
        pd.testing.assert_frame_equal(expected, actual, check_exact=False, atol=1e-6, rtol=1e-6)
        count += 1
    keys = ['case','method','active_dofs','subdivisions']
    expected, actual = [pd.read_csv(path/'accuracy_targets_r7.csv')[keys].sort_values(keys).reset_index(drop=True)
                        for path in (BASE,folder)]
    pd.testing.assert_frame_equal(expected,actual)
    trials = pd.read_csv(folder/'timing_trials_r7.csv')
    groups = trials.groupby(keys)
    recorded = pd.read_csv(BASE/'timing_trials_r7.csv')
    pd.testing.assert_series_equal(groups.size(), recorded.groupby(keys).size())
    if not (groups['repeat'].nunique()==30).all() or not np.all(trials.total_ms>0):
        raise ValueError('Incomplete timing trials')
    print(f'PASS: {count} non-timing CSVs, {len(actual)} qualifying meshes, {len(trials)} timing rows.')


if __name__ == '__main__':
    compare(Path(sys.argv[1]))
