"""Rerank both shared-cut constructions with exact rational weights."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import permutations
import json
from pathlib import Path


def counts(r, scale):
    if scale == 80:
        return ((20*r+1, 30*r-9, 10*r+4, 20*r+4), (20*r+1, 30*r-9, 10*r-1, 20*r+9))
    assert scale == 64
    return ((16*r+1, 24*r-7, 8*r+4, 16*r+2), (16*r+1, 24*r-7, 8*r-1, 16*r+7))


def columns(r, scale):
    n = scale*r
    sequences = ("BCA", "ABC", "ACB", "CAB")
    for case_counts in counts(r, scale):
        assert min(case_counts) > 0 and sum(case_counts) == n
        blocks = [word for word, k in zip(sequences, case_counts) for _ in range(k)]
        rows = []
        for j, word in enumerate(blocks):
            a = tuple(range(r))
            c = tuple(range(r+1, 3*r+1))
            if j >= n//2+1:
                a = a[::-1]
            if j >= n//2:
                c = c[::-1]
            group = {"A": a, "B": (r,), "C": c}
            rows.append(tuple(method for letter in word for method in group[letter]))
        yield rows


def summed_ranks(rows, n_methods):
    aggregate = [0]*n_methods
    for row in rows:
        for rank, method in enumerate(row, 1):
            aggregate[method] += rank
    return aggregate


def insert(row, cut, method):
    return row[:cut] + (method,) + row[cut:]


def certificate(r, scale):
    cols = tuple(columns(r, scale))
    n_methods = 3*r+1
    old = [summed_ranks(rows, n_methods) for rows in cols]
    before = [(a, b) for a, b in permutations(range(n_methods), 2)
              if 4*max(s[b]-s[a] for s in old) >= scale*r]
    assert before == [(i, r) for i in range(r)]

    b_cuts = [tuple(row.index(r)+1 for row in rows) for rows in cols]
    assert b_cuts[0] == b_cuts[1]
    assert sum(a != b for a,b in zip(*cols)) == 5
    with_entrant = [summed_ranks((insert(row, cut, n_methods) for row, cut in zip(rows, cuts)), n_methods+1)
                    for rows, cuts in zip(cols, b_cuts)]

    ceilings = []
    for rows in cols:
        # Exhaust all integral cuts on every distinct row. For each direction,
        # summing these per-row maxima upper-bounds any shared insertion.
        distinct = Counter(rows)
        maximum = [0]*r
        for row, multiplicity in distinct.items():
            original = [row.index(r) - row.index(i) for i in range(r)]
            after = [insert(row, cut, n_methods) for cut in range(len(row)+1)]
            for i, lead in enumerate(original):
                decrease = max(lead - (item.index(r) - item.index(i)) for item in after)
                maximum[i] += multiplicity*decrease
        ceilings.append(maximum)
    assert ceilings[0] == ceilings[1] == [scale*r//4+1]*r
    for i in range(r):
        assert [s[r] - s[i] - (t[r] - t[i]) for s,t in zip(old,with_entrant)] == [
            col[i] for col in ceilings
        ]

    def gap(a, b, ranks, w):
        return (w*(ranks[0][b]-ranks[0][a]) + (1-w)*(ranks[1][b]-ranks[1][a]))/(scale*r)

    windows = []
    for a, b in before:
        initial0 = gap(a, b, old, Fraction(0))
        initial1 = gap(a, b, old, Fraction(1))
        maximum_shift = Fraction(ceilings[0][a], scale*r)
        start = (Fraction(1,4)-initial0)/(initial1-initial0)
        end = (maximum_shift-initial0)/(initial1-initial0)
        assert end-start == Fraction(1, 10*r)
        w = (start + end)/2
        assert Fraction(3,8) <= w <= Fraction(5,8)
        losses = [(i,j) for i,j in before
                  if gap(i, j, old, w) >= Fraction(1,4) and gap(i, j, with_entrant, w) < 0]
        assert losses == [(a,b)]
        # Record the original and new leads independently of the window bound.
        pre = gap(a, b, old, w)
        post = gap(a, b, with_entrant, w)
        assert pre-Fraction(1,4) == -post == Fraction(1,2*scale*r)
        windows.append(dict(direction=a+1, start=str(start), end=str(end), witness_weight=str(w),
                            old_lead=str(pre), new_lead=str(post)))
    assert all(Fraction(y["start"]) > Fraction(x["end"]) for x,y in zip(windows, windows[1:]))
    assert all(Fraction(y["start"]) - Fraction(x["start"]) == Fraction(1,5*r)
               for x,y in zip(windows, windows[1:]))

    return dict(r=r, scale=scale, cases=scale*r, methods=n_methods, differing_incumbent_rows=5,
                differing_entrant_cuts=0, eligible=len(before), windows=windows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    operation = cli.add_mutually_exclusive_group()
    operation.add_argument("--output", type=Path)
    operation.add_argument("--verify", type=Path)
    args = cli.parse_args()
    result = {"instances": [certificate(r, scale) for scale in (80,64) for r in (2,3,4,7,12,25)]}
    serial = json.dumps(result, separators=(",", ":")) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(serial)
    if args.verify:
        assert json.loads(serial) == json.loads(args.verify.read_text(encoding="utf-8"))
    print("Verified both constructions, 12 boards, 106 strict reversals and zero differing entrant cuts.")


if __name__ == "__main__":
    main()
