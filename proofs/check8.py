from itertools import combinations, product

from check import rank_totals

def run(n, edges):
    assert all(sum(v in e for e in edges) == 3 for v in range(n))
    m = n + 1 + len(edges)
    vertices = list(range(n))
    neutral = n
    edge_methods = list(range(n + 1, m))
    incidences = [(v, b) for e, b in zip(edges, edge_methods) for v in e]
    matched = [set() for _ in range(3)]
    color_arcs = [[] for _ in range(3)]

    def split(j):
        if j == len(incidences):
            return True
        v, b = incidences[j]
        for color in range(3):
            if v in matched[color] or b in matched[color]:
                continue
            matched[color].update((v, b))
            color_arcs[color].append((v, b))
            if split(j + 1):
                return True
            color_arcs[color].pop()
            matched[color].difference_update((v, b))
        return False

    assert split(0)
    ballots = [vertices + [neutral] + edge_methods,
               vertices[::-1] + edge_methods[::-1] + [neutral]]
    for arcs, members in zip(color_arcs, matched):
        blocks = arcs + [(i,) for i in range(m) if i not in members]
        ballots += [[i for block in order for i in block] for order in (blocks, blocks[::-1])]
    n_masks = 1 << m
    full = rank_totals(ballots, n_masks - 1, m)
    eligible = [(i,j) for i,j in product(range(m),repeat=2) if full[j]-full[i]>=2]
    assert set(eligible) == {(v,t) for v in vertices for t in [neutral]+edge_methods} | {(neutral,b) for b in edge_methods}
    failures = [0] * n_masks
    for mask in range(n_masks):
        rank = rank_totals(ballots, mask, m)
        eligible_surviving = [(i,j) for i,j in eligible if mask >> i & 1 and mask >> j & 1]
        assert all(rank[i] <= rank[j] for i,j in eligible_surviving)
        failed = {p for p in eligible_surviving if rank[p[0]] == rank[p[1]]}
        assert failed == {(neutral,b) for (u,v),b in zip(edges,edge_methods)
                           if mask >> neutral & mask >> b & 1 and (mask >> u | mask >> v) & 1 == 0}
        failures[mask] = sum(1 << (b-n-1) for _,b in failed)
    for i in range(m):
        for mask in range(n_masks):
            if not mask >> i & 1:
                failures[mask] |= failures[mask | 1 << i]
    optimum = m
    for mask, actual in enumerate(failures):
        expected = sum(1 << j for j,(u,v) in enumerate(edges) if (mask >> u | mask >> v) & 1 == 0)
        assert actual == expected
        if not actual:
            optimum = min(optimum, mask.bit_count())
    return n_masks, len(eligible), optimum

tests = [('K4', 4, list(combinations(range(4),2))),
         ('K3,3', 6, list(product(range(3),range(3,6)))),
         ('Triangular prism', 6, list(combinations(range(3),2)) + list(combinations(range(3,6),2)) + [(v,v+3) for v in range(3)])]
for name, n, edges in tests:
    masks, eligible, optimum = run(n,edges)
    print(f'{name}: {masks:,} rosters and anchor masks, {eligible} eligible directions, optimum {optimum}; zero strict reversals.')
