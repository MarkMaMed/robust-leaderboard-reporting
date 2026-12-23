"""Verify the fixed-margin example by exact rank reconstruction."""

import argparse
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import permutations
import json
from pathlib import Path


@cache
def order(r, layout, a_ascending, c_ascending):
    a = tuple(range(r))
    c = tuple(range(r+1, 3*r+1))
    groups = {
        "A": a if a_ascending else a[::-1],
        "B": (r,),
        "C": c if c_ascending else c[::-1],
    }
    return tuple(i for group in layout for i in groups[group])


def build(r, case_counts):
    n = 400*r
    assert sum(case_counts) == n and min(case_counts) > 0
    types = tuple(t for t, count in zip(("BCA", "ABC", "ACB", "CAB"), case_counts) for _ in range(count))
    return Counter(order(r, t, j < n//2+5, j < n//2) for j,t in enumerate(types)), types


def ranks(rows, methods):
    result = [0]*methods
    for row, multiplicity in rows.items():
        for rank, method in enumerate(row, 1):
            result[method] += multiplicity*rank
    return result


def put(row, entrant, cut):
    return row[:cut] + (entrant,) + row[cut:]


def optimal_intervals(windows):
    chosen = []
    for left, right in sorted(windows, key=lambda w: w[1]):
        if not chosen or chosen[-1][1] < left:
            chosen.append((left,right))
    return len(chosen)


def audit(r, eta, tau):
    n, m = 400*r, 3*r+1
    case_counts = (
        (108*r+5, 138*r-45, 62*r+26, 92*r+14),
        (108*r+5, 138*r-45, 62*r+1, 92*r+39),
    )
    (first, seq_first), (second, seq_second) = [build(r, c) for c in case_counts]
    differing = sum(a != b for a,b in zip(seq_first, seq_second))
    assert differing == 25
    for j,(a,b) in enumerate(zip(seq_first,seq_second)):
        layout_a = order(r, a, j < n//2+5, j < n//2)
        layout_b = order(r, b, j < n//2+5, j < n//2)
        assert layout_a.index(r) == layout_b.index(r)
    old = [ranks(rows, m) for rows in (first,second)]
    selected = tuple((a,b) for a,b in permutations(range(m),2)
                     if max(Q(s[b]-s[a],n) for s in old) >= tau)
    assert selected == tuple((i,r) for i in range(r))
    updated = []
    for rows in (first,second):
        reranked = Counter({put(row,m,row.index(r)+1): count for row,count in rows.items()})
        updated.append(ranks(reranked,m+1))
        for a,b in selected:
            max_loss = 0
            for row,count in rows.items():
                old_gap = row.index(b) - row.index(a)
                possible = [put(row,m,cut) for cut in range(m+1)]
                max_loss += count * max(old_gap-(new.index(b)-new.index(a)) for new in possible)
            assert Q(max_loss,n) == tau+2*eta+Q(1,80*r)

    def lead(board, a, b, w):
        return (w*(board[0][b]-board[0][a])+(1-w)*(board[1][b]-board[1][a]))/n

    domain = Q(3,8), Q(5,8)
    weak = []
    strong = []
    record = []
    for i,b in selected:
        f0, f1 = lead(old,i,b,Q(0)), lead(old,i,b,Q(1))
        g0, g1 = lead(updated,i,b,Q(0)), lead(updated,i,b,Q(1))
        assert f1-f0 == g1-g0 == Q(1,8)
        weak.append((max(domain[0],(tau-f0)/(f1-f0)), min(domain[1],-g0/(g1-g0))))
        raw_strong = (tau+eta-f0)/(f1-f0), (-eta-g0)/(g1-g0)
        midpoint = sum(raw_strong)/2
        assert domain[0] <= midpoint <= domain[1]
        strong.append((max(domain[0],raw_strong[0]), min(domain[1],raw_strong[1])))
        at_start, at_end = lead(old,i,b,midpoint), lead(updated,i,b,midpoint)
        assert at_start == tau+eta+Q(1,160*r) and at_end == -eta-Q(1,160*r)
        record.append(dict(direction=i+1, midpoint=str(midpoint),
                           previous_lead=str(at_start), updated_lead=str(at_end)))

    ordinary_max = optimal_intervals(weak)
    ordinary_step = (80*eta*r+Q(1,2)).__floor__()+1
    assert ordinary_max == (r-1)//ordinary_step+1 <= 2
    assert optimal_intervals(strong) == r
    return dict(r=r, cases=n, methods=m, differing_incumbent_rows=differing, differing_entrant_cuts=0,
                ordinary_per_reader_length=ordinary_max, strong_per_reader_length=r,
                margin=str(eta), witnesses=record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--output", type=Path)
    output.add_argument("--verify", type=Path)
    args = parser.parse_args()
    result = {"instances": [audit(r, Q(1,100), Q(1,4)) for r in (2,3,8,12,25)]}
    serial = json.dumps(result, separators=(",", ":")) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(serial)
    else:
        assert result == json.loads(args.verify.read_text(encoding="utf-8"))
    print("Verified five boards, 50 fixed-margin reversals, and ordinary per-reader lengths at most two.")


if __name__ == "__main__":
    main()
