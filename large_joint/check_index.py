"""Check the sparse index in reverse, clipping each release by the new lead."""
import argparse
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from stress import TABLES, candidate_index, load


def verify(tag):
    start = perf_counter()
    names, _, _, n, counts = load(Path('inputs/bb') / (tag + '.tsv'), TABLES[tag])
    n_eligible, _, active = candidate_index(counts, n)
    m = len(names)
    g = len(counts)
    totals = counts.sum(2)
    full = 4 * (totals[:, None, :] - totals[:, :, None]) - n
    a, b = np.nonzero((full >= 0).any(axis=0))
    assert len(a) == n_eligible
    f = full[:, a, b]
    observed = set()
    for cap in (1, 2):
        for d in combinations(range(m), cap):
            stay = totals - counts[:, :, d].sum(2)
            h = stay[:, b] - stay[:, a]
            ok = ((h <= 0) & (f >= 0)).any(axis=0)
            for i, j in combinations(range(g), 2):
                cross = f[i] * h[j] - f[j] * h[i]
                ok |= ((h[i] < 0) & (h[j] > 0) & (cross >= 0))
                ok |= ((h[j] < 0) & (h[i] > 0) & (cross <= 0))
            for removed in d:
                ok &= (a != removed) & (b != removed)
            found = list(zip(a[ok], b[ok]))
            assert found == active.get(d, []), (tag, d, len(found), len(active.get(d, [])))
            if found:
                observed.add(d)
    assert observed == set(active)
    print(f'{tag}: exact reverse clipping matched all {m * (m + 1) // 2} withdrawal candidates '
          f'({perf_counter() - start:.3f} s)', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('table', choices=['bbh', 'mmlu'])
    verify(parser.parse_args().table)
