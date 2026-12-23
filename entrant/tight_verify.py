from itertools import permutations, combinations_with_replacement, combinations, product

def gap(order):
    return order.index('b')-order.index('a'), order.index('d')-order.index('c')

def det(a,b,c):
    return a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0])

def options(order):
    return {gap(order[:j]+'e'+order[j:]):j for j in range(5)}

single = {}
for perm in permutations('abcd'):
    order = ''.join(perm)
    pre = gap(order)
    post = options(order)
    best = tuple(min(row[k] for row in post) for k in range(2))
    if best in post:
        single.setdefault((*pre, pre[0]-best[0],pre[1]-best[1]),order)
pts={}
for combo in combinations_with_replacement(single,4):
    f,g,h,k=(sum(col) for col in zip(*combo))
    if h+k==2:
        pts.setdefault((f-1,g-1,h-1),[]).append(combo)
best_tuple = None
for x,y,z in combinations(pts,3):
    if not det(x,y,z):
        continue
    w=tuple(-a-b-c for a,b,c in zip(x,y,z))
    if w not in pts:
        continue
    points = tuple(sorted((x,y,z,w)))
    max_abs=max(map(abs, sum(points,())))
    abs_total=sum(map(abs,sum(points,())))
    if best_tuple is not None and (max_abs,abs_total)>best_tuple[:2]:
        continue
    for combos in product(*(pts[p] for p in points)):
        orders=tuple(tuple(single[s] for s in c) for c in combos)
        key=(max_abs,abs_total,len({o for c in orders for o in c}),orders,points)
        if best_tuple is None or key<best_tuple:
            best_tuple=key
_,_,_,orders,points = best_tuple
print('Tight examples use',orders)
print('Independent rank',det(*points[:3]))
for ls,p in zip(orders,points):
    pre=[gap(order) for order in ls]
    post=[options(order) for order in ls]
    best=[tuple(min(row[k] for row in d) for k in range(2)) for d in post]
    inser=[d[v] for d,v in zip(post,best)]
    pre_total=tuple(map(sum,zip(*pre)))
    post_total=tuple(map(sum,zip(*best)))
    assert sum(pre_total)-sum(post_total)==2
    print(ls, 'insert after these indices', inser, 'old and lowest new totals',pre_total,post_total)
