"""A strict one-cell example attaining the interior root count on a quarter interval.
Run with Python 3.9+ and assertions enabled. Smaller scores win. No external data.
"""
from fractions import Fraction as F
from itertools import permutations
import argparse, csv, json
from pathlib import Path

def rows(r):
    if not isinstance(r,int) or isinstance(r,bool) or r<2:raise ValueError(r)
    D,N,j=4*r,12*r+2,(r+1)//2
    n=4*N-1
    A=list(range(1,r+1))
    C=list(range(r+1,5*r+1))
    p=N
    a=15*r+1
    c=9*r+1
    b=N+1
    assert p+a+c+b==n
    split=sorted({0,1,p,p+a-1,p+a,p+a+c,n,(n+1)//2})
    for l,h in zip(split,split[1:]):
        aa,cc=(A,C) if l<(n+1)//2 else (A[::-1],C[::-1])
        order=( [0]+cc[:-j]+aa+cc[-j:] if l==0 else
                [0]+cc+aa if l<p else
                aa+[0]+cc if l<p+a else
                aa+cc+[0] if l<p+a+c else cc+aa+[0])
        second=[0]*len(order)
        for ix,id_ in enumerate(order):second[id_]=2*ix
        first=second[:]
        if l==p+a-1:first[0]=2*len(order)
        yield l,h,first,second,1 if l<p else 2*len(order)+1

def ranks(scores):
    assert len(set(scores))==len(scores)
    p=[0]*len(scores)
    for k,i in enumerate(sorted(range(len(scores)),key=scores.__getitem__)):p[i]=k
    return p
def export(r,path):
    with path.open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['case','candidate','metric_1','metric_2'])
        for l,h,x,y,e in rows(r):
            for t in range(l,h):
                for z,(a,b) in enumerate(zip(x+[e],y+[e])):
                    w.writerow([t+1,'B' if z==0 else f'A{z}' if z<=r else 'entry' if z>5*r else f'C{z-r}',a,b])

def verify(r):
    n,m,D,N,j=48*r+7,5*r+1,4*r,12*r+2,(r+1)//2
    tau=F(n,4)
    old=[[0]*m for _ in range(2)]
    post=[[0]*m for _ in range(2)]
    adverse=[[0]*(r+1) for _ in range(2)]
    case_count=change=kdist=types=0
    for l,h,x,y,e in rows(r):
        types+=1
        mult=h-l
        case_count+=mult
        change+=mult*sum(a!=b for a,b in zip(x,y))
        assert x[1:]==y[1:]
        kdist+=mult*sum((a<x[0])!=(b<y[0]) for a,b in zip(x[1:],y[1:]))
        assert ranks(x+[e])[-1]==ranks(y+[e])[-1]
        for z,col in enumerate((x,y)):
            a,b=ranks(col),ranks(col+[e])
            for i in range(m):
                old[z][i]+=mult*a[i]
                post[z][i]+=mult*b[i]
                if 0<i<=r:adverse[z][i]+=mult*(a[0]<a[i])
    assert (case_count,change,kdist)==(n,1,D)
    eligible={(i,k) for i,k in permutations(range(m),2) if max(u[k]-u[i] for u in old)>=tau}
    assert eligible=={(i,0) for i in range(1,r+1)}
    for k in range(1,D+1):
        g=4*r+1-k-r*(k>D-j)
        assert [u[0]-u[r+k] for u in old]==[g+D+1,g]
    windows=[]
    lo,hi=F(3,8),F(5,8)
    for i in range(1,r+1):
        h=N-2*r+j-i
        assert [u[0]-u[i] for u in old]==[h+D,h]
        assert [v[i] for v in adverse]==[N,N]
        assert [u[0]-u[i] for u in post]==[h+D-N,h-N]
        a,b=(tau-h)/D,F(N-h,D)
        c=(a+b)/2
        assert lo<a<c<b<=hi and (not windows or a>windows[-1][1])
        assert h+c*D-tau==F(1,8) and h+c*D-N==-F(1,8)
        windows.append((a,b))
    roots=[(tau-i)/D for i in range(-D,N+1) if lo<(tau-i)/D<hi]
    assert set(roots)=={a for a,b in windows}
    assert len(roots)==r
    return dict(r=r,n=n,m=m,types=types,changed_scores=change,kendall=kdist,
                eligible=len(eligible),interior_roots=len(roots),
                margin=str(F(1,8*n)),windows=[[str(x),str(y)] for x,y in windows])
if __name__=='__main__':
    if not __debug__:raise RuntimeError("Enable assertions")
    ap=argparse.ArgumentParser()
    ap.add_argument('--max-r',type=int,default=32)
    ap.add_argument('--csv',type=Path)
    ap.add_argument('--write',type=Path)
    args=ap.parse_args()
    if args.max_r<2:ap.error('at least two')
    data=[verify(i) for i in range(2,args.max_r+1)]
    if args.csv:export(args.max_r,args.csv)
    if args.write:
        with args.write.open('x') as out:json.dump(data,out,indent=2)
    print(len(data),'tables',sum(v['eligible'] for v in data),'strict interior witnesses')

