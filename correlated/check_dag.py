"""Exact two-direction checks for entrants constrained by a layered DAG."""
from collections import namedtuple
from fractions import Fraction as F
from itertools import combinations, product
from random import Random

Arc = namedtuple("Arc", "end cuts cases", defaults=((),))
DIRECTIONS = (("a", "b"), ("c", "d"))
Game = namedtuple("Game", "table offsets outgoing departure directions", defaults=((), DIRECTIONS))
TAU = F(1, 4)


def gap(groups, direction):
    ranks = {}
    rank = 1
    for group in groups:
        ranks.update((method, rank) for method in group)
        rank += len(group)
    ahead, behind = direction
    return ranks[behind] - ranks[ahead]


def arc_cases(game, node, arc):
    offset = game.offsets[node]
    return arc.cases or tuple(range(offset, offset + len(arc.cuts)))


def prepare(game):
    table = game.table
    g = len(table[0])
    assert all(len(row) == g for row in table)
    assert len(game.directions) == 2
    assert all(isinstance(x, str) and len(x) == 1 and x != "@"
               for pair in game.directions for x in pair)
    assert all(set(pair).isdisjoint(game.departure) for pair in game.directions)
    assert all(isinstance(group, str) and group and "@" not in group
               for row in table for order in row for group in order)
    assert all(len(set("".join(order))) == len("".join(order))
               for row in table for order in row)
    surviving = tuple(
        tuple(tuple(group for block in order
                    if (group := "".join(m for m in block if m not in game.departure)))
              for order in row)
        for row in table
    )

    def totals(orders):
        return tuple(tuple(sum(gap(row[j], pair) for row in orders)
                           for pair in game.directions) for j in range(g))

    live = {len(game.outgoing) - 1}
    for node in reversed(range(len(game.outgoing) - 1)):
        if any(arc.end in live for arc in game.outgoing[node]):
            live.add(node)
    if 0 not in live:
        raise ValueError("No source-to-sink path")
    labels = {}
    prefixes = {0: frozenset()}
    for node, arcs in enumerate(game.outgoing):
        for index, arc in enumerate(arcs):
            assert arc.end > node and arc.cuts
            assert game.offsets[arc.end] == game.offsets[node] + len(arc.cuts)
            assert all(len(row) == g for row in arc.cuts)
            effects = [[0, 0] for _ in range(g)]
            case_ids = arc_cases(game, node, arc)
            assert len(case_ids) == len(arc.cuts) == len(set(case_ids))
            assert all(0 <= case < len(table) for case in case_ids)
            if node in prefixes and arc.end in live:
                assert prefixes[node].isdisjoint(case_ids)
                filled = prefixes[node].union(case_ids)
                assert prefixes.setdefault(arc.end, filled) == filled
            for case, cut_row in zip(case_ids, arc.cuts):
                row = surviving[case]
                for j, (order, cut) in enumerate(zip(row, cut_row)):
                    assert 0 <= cut <= len(order)
                    before = frozenset("".join(order[:cut]))
                    for i, (ahead, behind) in enumerate(game.directions):
                        effects[j][i] += int(behind not in before) - int(ahead not in before)
            labels[node, index] = tuple(map(tuple, effects))
    assert game.offsets[0] == 0 and game.offsets[-1] == len(table)
    assert prefixes[len(game.outgoing)-1] == set(range(len(table)))
    return totals(table), totals(surviving), surviving, labels


def solve_square(matrix):
    """Solve a square rational augmented system, returning None if singular."""
    size = len(matrix)
    rows = [list(map(F, row)) for row in matrix]
    for col in range(size):
        pivot = next((j for j in range(col, size) if rows[j][col]), None)
        if pivot is None:
            return None
        rows[col], rows[pivot] = rows[pivot], rows[col]
        rows[col] = [value / rows[col][col] for value in rows[col]]
        for j in range(size):
            if j != col and rows[j][col]:
                multiplier = rows[j][col]
                rows[j] = [a - multiplier * b for a, b in zip(rows[j], rows[col])]
    return tuple(row[-1] for row in rows)


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def simplex_witness(slacks, strict):
    """Rows contain slack at each simplex generator. Return feasible mixing mass."""
    size = len(slacks[0])
    identity = [tuple(int(i == j) for j in range(size)) for i in range(size)]
    found = {}
    for active in combinations(identity + slacks, size - 1):
        point = solve_square([(1,) * (size + 1)] + [row + (0,) for row in active])
        if point is None or min(point) < 0 or any(dot(row, point) < 0 for row in slacks):
            continue
        if not strict:
            return point
        # If each loss slack is positive somewhere in the closed polytope,
        # their two witnesses can be averaged to make both positive.
        for i in (2, 3):
            if dot(slacks[i], point) > 0:
                found[i] = point
        if len(found) == 2:
            return tuple((a + b) / 2 for a, b in zip(found[2], found[3]))
    return None


def support_test(old, old_total, post, post_total, support, rho, threshold, strict):
    rho = F(rho)
    assert 0 <= rho <= 1
    threshold = F(threshold)
    g = len(old)
    eta = (1 - F(rho)) / g
    if not support:
        slacks = tuple(eta * a - threshold for a in old_total)
        losses = tuple(-eta * a for a in post_total)
        if min(slacks) >= 0 and (min(losses) > 0 if strict else min(losses) >= 0):
            return (eta,) * g
        return None
    slacks = [
        tuple(eta * old_total[i] + rho * old[j][i] - threshold for j in support)
        for i in range(2)
    ] + [
        tuple(-eta * post_total[i] - rho * value[i] for value in post)
        for i in range(2)
    ]
    mass = simplex_witness(slacks, strict)
    if mass is None:
        return None
    weights = [eta] * g
    for j, value in zip(support, mass):
        weights[j] += rho * value
    return tuple(weights)


def pair_total(effects):
    return tuple(map(sum, zip(*effects)))


def add(left, right):
    return tuple(a + b for a, b in zip(left, right))


def project(effects, support):
    outside = tuple(sum(value[i] for j, value in enumerate(effects) if j not in support)
                    for i in range(2))
    return tuple(effects[j] for j in support) + (outside,)


def projected_dp(game, rho, tau=TAU, strict=False, max_support=4):
    rho = F(rho)
    assert 0 <= rho <= 1
    tau = F(tau)
    old, survivor, _, labels = prepare(game)
    g, threshold = len(old), len(game.table) * tau
    old_total, survivor_total = pair_total(old), pair_total(survivor)
    supports = (support for size in range(1, min(max_support, g) + 1)
                for support in combinations(range(g), size)) if rho else iter([()])
    for support in supports:
        states = [{} for _ in game.outgoing]
        states[0][((0, 0),) * (len(support) + 1)] = None
        for node, outgoing in enumerate(game.outgoing):
            for index, arc in enumerate(outgoing):
                increment = project(labels[node, index], support)
                for record in states[node]:
                    new = tuple(add(a, b) for a, b in zip(record, increment))
                    states[arc.end].setdefault(new, (node, record, index))
        sink = len(states) - 1
        for record in states[sink]:
            post = tuple(add(survivor[j], effect) for j, effect in zip(support, record))
            post_total = add(survivor_total, pair_total(record))
            weights = support_test(old, old_total, post, post_total, support,
                                   rho, threshold, strict)
            if weights is not None:
                path = []
                node = sink
                while node:
                    node, record, index = states[node][record]
                    path.append((node, index))
                return weights, tuple(reversed(path))
    return None


def paths(game, node=0):
    if node == len(game.outgoing) - 1:
        yield ()
    else:
        for index, arc in enumerate(game.outgoing[node]):
            for tail in paths(game, arc.end):
                yield ((node, index),) + tail


def full_post(game, surviving, path):
    g = len(surviving[0])
    totals = [[0, 0] for _ in range(g)]
    for node, index in path:
        arc = game.outgoing[node][index]
        for case, cut_row in zip(arc_cases(game, node, arc), arc.cuts):
            row = surviving[case]
            for j, (order, cut) in enumerate(zip(row, cut_row)):
                with_entrant = order[:cut] + ("@",) + order[cut:]
                for i, pair in enumerate(game.directions):
                    totals[j][i] += gap(with_entrant, pair)
    return tuple(map(tuple, totals))


def brute(game, rho, tau=TAU, strict=False):
    rho = F(rho)
    assert 0 <= rho <= 1
    tau = F(tau)
    old, _, surviving, _ = prepare(game)
    support = tuple(range(len(old))) if rho else ()
    for path in paths(game):
        post = full_post(game, surviving, path)
        weights = support_test(old, pair_total(old), post, pair_total(post), support,
                               rho, len(game.table) * tau, strict)
        if weights is not None:
            return weights, path
    return None


def check(game, rho, strict=False):
    rho = F(rho)
    assert 0 <= rho <= 1
    actual = projected_dp(game, rho, strict=strict)
    expected = brute(game, rho, strict=strict)
    assert (actual is None) == (expected is None)
    if actual is not None:
        weights, path = actual
        assert sum(weights) == 1 and min(weights) >= (1 - rho) / len(weights)
        assert sum(w > (1 - rho) / len(weights) for w in weights) <= 4
        assert path in tuple(paths(game))
        old, _, surviving, _ = prepare(game)
        new = full_post(game, surviving, path)
        assert min(dot(weights, row) for row in zip(*old)) >= TAU * len(game.table)
        largest = max(dot(weights, row) for row in zip(*new))
        assert largest < 0 if strict else largest <= 0
    return actual is not None


def adjacent_diameter(game, rho):
    """Max signed effect difference over adjacent paths and W_rho generators."""
    rho = F(rho)
    assert 0 <= rho <= 1
    old, _, _, labels = prepare(game)
    g = len(old)
    sink = len(game.outgoing) - 1
    reachable = {0}
    for node, arcs in enumerate(game.outgoing):
        if node in reachable:
            reachable.update(arc.end for arc in arcs)
    live = {sink}
    for node in reversed(range(sink)):
        if any(arc.end in live for arc in game.outgoing[node]):
            live.add(node)
    best = F(0)
    for generating in range(g):
        eta = (1 - F(rho)) / g
        weight = tuple(eta + rho * (j == generating) for j in range(g))
        for direction, sign in product(range(2), (-1, 1)):
            score = {key: sign * dot(weight, tuple(value[direction] for value in effect))
                     for key, effect in labels.items()}
            states = [{} for _ in game.outgoing]

            def advance(u, v, value):
                if u == v:
                    return value
                states[u][v] = max(states[u].get(v, value), value)
                return F(0)

            for u, arcs in enumerate(game.outgoing):
                if u in reachable and u in live:
                    for (i, a), (j, b) in combinations(enumerate(arcs), 2):
                        if a.end in live and b.end in live:
                            delta = score[u, i] - score[u, j]
                            best = max(best, advance(a.end, b.end, delta),
                                       advance(b.end, a.end, -delta))
                for v in range(sink + 1):
                    if v not in states[u]:
                        continue
                    value = states[u][v]
                    # Advance the earlier node in the topological order.
                    if u < v:
                        for i, a in enumerate(arcs):
                            if a.end in live:
                                best = max(best, advance(a.end, v, value + score[u, i]))
                    else:
                        for j, b in enumerate(game.outgoing[v]):
                            if b.end in live:
                                best = max(best, advance(u, b.end, value - score[v, j]))
    return best


def brute_diameter(game, rho):
    rho = F(rho)
    assert 0 <= rho <= 1
    old, _, surviving, _ = prepare(game)
    g, sink = len(old), len(game.outgoing) - 1
    best = F(0)
    for left, right in combinations(paths(game), 2):
        common = set(node for node, _ in left) & set(node for node, _ in right)
        common_nodes = sorted(common | {sink})
        segments = sum(
            tuple(arc for arc in left if lo <= arc[0] < hi) !=
            tuple(arc for arc in right if lo <= arc[0] < hi)
            for lo, hi in zip(common_nodes, common_nodes[1:])
        )
        if segments != 1:
            continue
        a, b = full_post(game, surviving, left), full_post(game, surviving, right)
        for j, i in product(range(g), range(2)):
            diff = tuple(x[i] - y[i] for x, y in zip(a, b))
            best = max(best, abs((1 - rho) * F(sum(diff), g) + rho * diff[j]))
    return best


def correlated_example(n):
    table = (("badc", "acbd"),) * n
    # Two explicit branches in a case-layered DAG, rejoining only at the sink.
    offsets = (0,) + tuple(t for t in range(1, n) for _ in range(2)) + (n,)
    sink = 2 * n - 1
    outgoing = [(Arc(1, ((1, 4),)), Arc(2, ((3, 4),)))]
    for t in range(1, n):
        for branch, cut in enumerate((1, 3)):
            end = sink if t == n - 1 else 1 + 2 * t + branch
            outgoing.append((Arc(end, ((cut, 4),)),))
    return Game(table, offsets, tuple(outgoing) + ((),))


def locked_blocks(a):
    ballast = (21 * a - 1) // 4
    n = 7 * a + ballast
    table = (("badc",),) * (7 * a) + (("acbd",),) * ballast
    outgoing = tuple((Arc(k + 1, ((1,),) * 7), Arc(k + 1, ((3,),) * 7)) for k in range(a))
    outgoing += ((Arc(a + 1, ((4,),) * ballast),), ())
    return Game(table, tuple(range(0, 7 * a + 1, 7)) + (n,), outgoing)


def tight_support(repeats=1, strict=False):
    table = (("abcd",) * 4, ("abcd",) * 4,
             ("bacd", "bcda", "bacd", "abdc"),
             ("bcda", "dabc", "dabc", "abdc")) * repeats
    cuts = ((4, 4, 4, 4), (4, 4, 4, 4), (1, 3, 1, 3), (3, 3, 3, 3)) * repeats
    if strict:
        table += (("bdac",) * 4,) * 3 + (("acbd",) * 4,) * 4
        cuts += ((2,) * 4,) * 3 + ((4,) * 4,) * 4
    return Game(table, (0, len(table)), ((Arc(1, cuts),), ()))


def cross_criteria():
    table = (("badc", "badc", "acbd", "abcd"),)
    correlated = ((1, 1, 4, 4), (3, 3, 4, 4))
    marginal_product = tuple((i, j, 4, 4) for i, j in product((1, 3), repeat=2))
    return tuple(Game(table, (0, 1), (tuple(Arc(1, (cut,)) for cut in cuts), ()))
                 for cuts in (correlated, marginal_product))


def dominated_cut_example():
    table = (("bdac",),) * 6 + (("acbd",),) * 8
    valid = ((4,),) + ((2,),) * 5 + ((4,),) * 8
    invalid = ((2,),) + ((4,),) * 13
    return Game(table, (0, len(table)), ((Arc(1, valid), Arc(1, invalid)), ()))


def random_game(rng, trial):
    n, g = rng.randint(1, 4), rng.randint(1, 5)
    departure = ("x",) if trial % 4 == 0 else ()
    table = []
    for _ in range(n):
        row = []
        for _ in range(g):
            order = rng.sample("abcd" + "".join(departure), 4 + len(departure))
            row.append("".join(order))
        table.append(tuple(row))
    # A random weak-order group, independent of the graph.
    if trial % 3 == 0:
        order = table[0][0]
        table[0] = ((order[:2], *order[2:]),) + table[0][1:]
    widths = [1] + [rng.randint(1, 2) for _ in range(n - 1)] + [1]
    offsets = tuple(t for t, width in enumerate(widths) for _ in range(width))
    layers = [tuple(i for i, value in enumerate(offsets) if value == t) for t in range(n + 1)]
    outgoing = []
    for t, layer in enumerate(layers[:-1]):
        bounds = [sum(any(m not in departure for m in group) for group in order)
                  for order in table[t]]
        for _ in layer:
            outgoing.append(tuple(Arc(rng.choice(layers[t + 1]),
                                      (tuple(rng.randint(0, bound) for bound in bounds),))
                                  for _ in range(rng.randint(int(trial % 10 != 0), 2))))
    return Game(tuple(table), offsets, tuple(outgoing) + ((),), departure)


def scheduled_example():
    # One path visits the cases in reverse order, the other uses a block.
    table = (("badc", "acbd"),) * 2
    return Game(table, (0, 1, 2),
                ((Arc(1, ((1, 4),), (1,)), Arc(2, ((3, 4), (3, 4)))),
                 (Arc(2, ((1, 4),), (0,)),), ()))


def positive_family(rng, trial):
    g = 1 + trial % 5
    columns = [rng.sample(["bdac"] * 3 + ["acbd"] * 4, 7) for _ in range(g)]
    table = tuple(zip(*columns))
    good = tuple(tuple(2 if order == "bdac" else 4 for order in row) for row in table)
    other = tuple(tuple(rng.randrange(5) for _ in row) for row in table)
    # Either path is an arbitrary correlated seven-case profile. Removing the
    # constructive path on some trials creates mixed positive/negative tests.
    arcs = (Arc(1, other),) + ((Arc(1, good),) if trial % 3 != 0 else ())
    return Game(table, (0, len(table)), (arcs, ()))


def main():
    # Regression: naive binary64 evaluation makes (1/49)*49 < 1.
    for rho in (0, 1):
        weights = support_test(((1,1),)*49, (49,49), (), (0,0), (), 0, 1, False)
        assert weights == (F(1,49),)*49
        assert projected_dp(tight_support(),rho)==projected_dp(tight_support(),F(rho))
        assert adjacent_diameter(locked_blocks(1),rho)==F(7)
    try:
        prepare(Game((("abcd",),), (0,1), ((),())))
    except ValueError as exc:
        assert "No source-to-sink path" in str(exc)
    else:
        raise AssertionError("Disconnected graph")
    print("Integer radii, exact 49-coordinate boundary and disconnected sink checked")
    rho = F(1, 6)
    for n in (2, 3, 8):
        game = correlated_example(n)
        assert not check(game, rho) and not check(game, rho, strict=True)
        old, _, surviving, _ = prepare(game)
        high = (F(7, 12), F(5, 12))
        assert all(F(dot(high, row), n) == TAU for row in zip(*old))
        posts = [full_post(game, surviving, path) for path in paths(game)]
        weighted = [tuple(F(dot(high, row), n) for row in zip(*post)) for post in posts]
        assert set(weighted) == {(F(-1, 3), F(1, 4)), (F(1, 4), F(-1, 3))}
        midpoint = tuple(sum(column) / 2 for column in zip(*weighted))
        assert midpoint == (F(-1, 24), F(-1, 24))
        d = adjacent_diameter(game, rho)
        assert d == brute_diameter(game, rho) == F(7 * n, 12)
        print(f"locked cases n={n}, exact optimum=1/4, convex optimum=-1/24, "
              f"gap=7/24, old bound={F(7, 24 * n)}, D={d}")

    alternate = scheduled_example()
    assert not check(alternate, rho) and not check(alternate, rho, strict=True)
    assert adjacent_diameter(alternate, rho) == brute_diameter(alternate, rho) == F(7, 6)
    print("reordered case assignments and unequal path lengths match brute paths")
    exact, marginal = cross_criteria()
    assert not check(exact, F(0)) and check(marginal, F(0))
    print("product of exact criterion marginals creates a false tied loss")
    assert check(dominated_cut_example(), F(0), strict=True)
    print("locally dominated cut lies on the only strictly feasible complete path")
    orders = (("bcad",),) * 2 + (("cbad",),) * 2 + (("abcd",),) * 3 + (("acbd",),) * 3
    cuts = ((2,),) * 4 + ((4,),) * 6
    overlapping = Game(orders, (0, len(orders)), ((Arc(1, cuts),), ()),
                       directions=(("a", "b"), ("a", "c")))
    assert check(overlapping, F(0), strict=True)
    print("overlapping directions correctly give a strict joint loss")

    for game, strict in ((tight_support(), False), (tight_support(17, True), True)):
        assert check(game, F(1), strict=strict)
        assert projected_dp(game, F(1), strict=strict, max_support=3) is None
        if not strict:
            assert not check(game, F(1), strict=True)
        print(f"four free coordinates necessary, strict={strict}, n={len(game.table)}")

    for a in (1, 5, 9):
        game = locked_blocks(a)
        n = len(game.table)
        assert not check(game, F(0)) and not check(game, F(0), strict=True)
        old, _, surviving, _ = prepare(game)
        assert old[0][0] == old[0][1] == (7 * a - 1) // 2
        assert min(max(full_post(game, surviving, path)[0]) for path in paths(game)) == 3
        d = adjacent_diameter(game, F(0))
        assert d == brute_diameter(game, F(0)) == 7
        assert F(3, n) + F(1, 2 * n) == F(d, 2 * n)
        print(f"7-case blocks a={a}, n={n}, exact optimum={F(3, n)}, "
              f"convex optimum={F(-1, 2 * n)}, D={d}, tight gap={F(d, 2 * n)}")

    rng = Random(20261219)
    counts = [0, 0]
    games = []
    missing = []
    for trial in range(240):
        game = random_game(rng, trial) if trial < 160 else positive_family(rng, trial)
        if next(paths(game), None) is None:
            missing.append(trial)
            try:
                prepare(game)
            except ValueError as exc:
                assert "No source-to-sink path" in str(exc)
            else:
                raise AssertionError("Disconnected input accepted")
        else:
            games.append((trial, game))
    assert missing == [0,20,30,40,70,80,110]
    print("Original 240 draws: 233 reachable, 7 disconnected inputs explicitly rejected")
    # Keep the reachable fixtures. Supplement each empty draw at the same
    # radius using a separate stream that requires an arc at every non-sink.
    extra = Random(20261220)
    for trial in missing:
        games.append((trial,random_game(extra, trial+1)))
    assert len(games)==240
    for trial, game in games:
        rho = (F(0), F(1, 4), F(1))[trial % 3]
        for strict in (False, True):
            counts[strict] += check(game, rho, strict=strict)
        assert adjacent_diameter(game, rho) == brute_diameter(game, rho)
    print(f"240 random DAGs, 480 feasibility decisions: {counts[0]} tie-loss and "
          f"{counts[1]} strict-loss positives; 240 adjacency bounds matched brute paths")


if __name__ == "__main__":
    main()

