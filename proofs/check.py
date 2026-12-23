from itertools import combinations, product

def edges_on_four():
    possible = list(combinations(range(4), 2))
    for selected in range(1, 64):
        yield [e for j, e in enumerate(possible) if selected >> j & 1]

def profile32(edges, n_vertices):
    a, b = n_vertices, n_vertices + 1
    result = []
    for u, v in edges:
        rest = [k for k in range(n_vertices) if k not in (u, v)]
        initial = [[a, u, v, b, *rest]] * 3 + [[a, b, u, v, *rest]] * 4 + [[b, a, u, v, *rest]] * 9
        swap = {a: b, b: a}
        result.append(initial + [[swap.get(k, k) for k in row[::-1]] for row in initial])
    return result

def profile24(edges, n_vertices):
    incidence = [(i, v) for i, e in enumerate(edges) for v in e]
    used_edge = [set() for _ in edges]
    used_vertex = [set() for _ in range(n_vertices)]
    colors = {}
    def assign(j):
        if j == len(incidence):
            return True
        i, v = incidence[j]
        for c in sorted({0, 1, 2} - used_edge[i] - used_vertex[v]):
            colors[i, v] = c
            used_edge[i].add(c)
            used_vertex[v].add(c)
            if assign(j + 1):
                return True
            used_edge[i].remove(c)
            used_vertex[v].remove(c)
        return False
    assert assign(0)
    slots = [[] for _ in range(12)]
    for (i, v), color in colors.items():
        a, b = n_vertices + 2 * i, n_vertices + 2 * i + 1
        for j in (0, 1):
            slots[4 * color + j].append((a, v))
            slots[4 * color + j + 2].append((v, b))
    for i, used in enumerate(used_edge):
        a, b = n_vertices + 2 * i, n_vertices + 2 * i + 1
        slots[4 * next(iter({0, 1, 2} - used))].append((b, a))
    m = n_vertices + 2 * len(edges)
    ballots = []
    for slot in slots:
        matched = [v for arc in slot for v in arc]
        assert len(matched) == len(set(matched))
        blocks = slot + [(v,) for v in range(m) if v not in matched]
        ballots.extend([[v for row in order for v in row] for order in (blocks, blocks[::-1])])
    return ballots

def rank_totals(ballots, mask, m):
    totals = [0] * m
    for ballot in ballots:
        rank = 0
        for v in ballot:
            if mask >> v & 1:
                totals[v] += rank
                rank += 1
    return totals

def certify24(ballots, edges, m):
    all_mask = (1 << m) - 1
    full = rank_totals(ballots, all_mask, m)
    eligible = [(a,b) for a,b in product(range(m), repeat=2) if full[b] - full[a] >= 6]
    assert len(eligible) == len(edges)**2
    constraints = []
    for a,b in eligible:
        endpoints = (1 << a) | (1 << b)
        base_ranks = rank_totals(ballots, endpoints, m)
        base = base_ranks[b] - base_ranks[a]
        positive = []
        for j in range(m):
            if endpoints >> j & 1:
                continue
            ranks = rank_totals(ballots, endpoints | (1 << j), m)
            delta = ranks[b] - ranks[a] - (base_ranks[b] - base_ranks[a])
            if delta < 0:
                base += delta
            elif delta > 0:
                positive.append((1 << j, delta))
        constraints.append((base, positive))
    graph_covers = [all(mask >> u & 1 or mask >> v & 1 for u,v in edges) for mask in range(16)]
    for mask in range(all_mask + 1):
        min_gap = min(base + sum(delta for bit,delta in positive if bit & mask) for base,positive in constraints)
        expected = graph_covers[mask & 15]
        assert (min_gap > 0) == expected
        assert (min_gap >= 0) == expected
    return all_mask + 1

def certify32(profiles, edges):
    all_mask = 63
    a,b = 4,5
    eligible = set()
    gaps_by_mask = []
    for mask in range(64):
        totals = [rank_totals(ballots, mask, 6) for ballots in profiles]
        if mask == all_mask:
            eligible = {(i,j) for i,j in product(range(6),repeat=2) if max(t[j]-t[i] for t in totals) >= 8}
        gaps_by_mask.append([t[b]-t[a] for t in totals])
    assert eligible == {(a,b)}
    q = len(edges)
    for anchor in range(64):
        expected = all(anchor >> u & 1 or anchor >> v & 1 for u,v in edges)
        for x in (3,4):  # rho=x/4. The common denominator and ballot count are positive.
            minimum = min(x*q*min(gaps) + (4-x)*sum(gaps)
                          for s,gaps in enumerate(gaps_by_mask) if s & (anchor | 48) == (anchor | 48))
            assert (minimum > 0) == expected
            assert (minimum >= 0) == expected

def main():
    total = 0
    n_graphs = 0
    half_checks = 0
    for edges in edges_on_four():
        n_graphs += 1
        total += certify24(profile24(edges, 4), edges, 4 + 2 * len(edges))
        certify32(profile32(edges, 4), edges)
        original_optimum = min(mask.bit_count() for mask in range(16) if all(mask >> u & 1 or mask >> v & 1 for u,v in edges))
        for k in range(5):
            diff = 2*k - 4 - 2
            i, t = max(diff,0), max(-diff,0)
            padded = edges + [(4+i+3*j+u,4+i+3*j+v) for j in range(t) for u,v in combinations(range(3),2)]
            ballots = profile32(padded, 4+i+3*t)
            m = 4+i+3*t+2
            fulls = [rank_totals(profile, (1<<m)-1, m) for profile in ballots]
            for totals in fulls:
                assert {(a,b) for a,b in product(range(m), repeat=2) if totals[b]-totals[a] >= 8} == {(m-2,m-1)}
            assert m % 2 == 0 and m//2 == k+2*t
            assert (original_optimum + 2*t <= m//2) == (original_optimum <= k)
            half_checks += 1
    print(f'24 ballots: {n_graphs} graphs, {total:,} anchor masks per tie policy.')
    print(f'32 ballots: {n_graphs} graphs, {64*n_graphs:,} anchor masks for each rho and tie policy.')
    print(f'Half budgets: {half_checks} graph/target combinations checked.')

if __name__ == '__main__':
    main()
