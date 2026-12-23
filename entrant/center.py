"""The identical-count counterexample. See projected.py for nonuniform baselines."""
def profiles():
    # Same pairwise beat counts and same two old margins. Different joint losses.
    def check(rows):
        C=tuple(sum(s.index(i)<s.index(j) for s in rows) for i in 'abcd' for j in 'abcd')
        def gap(s):return s.index('b')-s.index('a'),s.index('d')-s.index('c')
        sums={(0,0)}
        for s in rows:
            steps=[gap(s[:i]+'x'+s[i:]) for i in range(5)]
            sums={(x+u,y+v) for x,y in sums for u,v in steps}
        assert tuple(map(sum,zip(*(gap(s) for s in rows))))==(1,1)
        return C,any(max(x,y)<=0 for x,y in sums)
    A,B=map(check,[['abcd','bdac','cadb'],['abcd','badc','cdab']])
    assert A[0]==B[0] and A[1] and not B[1]
    print("Identical count tensors, opposite joint decisions")
if __name__=='__main__':
    if not __debug__:raise SystemExit('Use assertions')
    profiles()
