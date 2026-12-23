"""Two criteria, explicit strict orders and an arbitrary gap between reader rules."""
from fractions import Fraction as F

def verify(k):
    n=8*k
    A,B,C=[[f"{s}{j}" for j in range(k)] for s in "abc"]
    dom=(2*k+1,2*k-3,4*k+2)
    assert sum(dom)==n
    leads=[]
    for j in range(2):
        old=[0]*k;new=[0]*k;worst=[0]*k
        for t in range(n):
            if t<dom[0]:row=B+A+C; insertion=k
            elif t<dom[0]+dom[1]:row=A+B+C;insertion=3*k
            else:
                offset=t-dom[0]-dom[1]
                row=[]
                for i in range(k):
                    increase=2*k*(j+1)-2*i-2
                    assert 0<=increase<=dom[2]
                    row.extend((A[i],C[i],B[i]) if offset<increase else (A[i],B[i],C[i]))
                insertion=3*k
            def rank(r):return {m:z for z,m in enumerate(r)}
            assert len(row)==len(set(row))==3*k
            before=rank(row)
            after=rank(row[:insertion]+["new"]+row[insertion:])
            for i in range(k):
                a,b=A[i],B[i]
                gap=before[b]-before[a]
                old[i]+=gap
                new[i]+=after[b]-after[a]
                worst[i]+=gap-int(gap<0)
                if k<=8:
                    assert gap-int(gap<0)==min(gap+int(h<=before[b])-int(h<=before[a])
                                              for h in range(len(row)+1))
        assert old==[2*k*(j+1)-2*i for i in range(k)]
        assert new==worst==[x-(2*k+1) for x in old]
        leads.append((old,new))
    right=F(-1)
    for i in range(k):
        l=F(2*i,2*k);r=F(2*i+1,2*k)
        assert right<l<r<=1
        right=r
        def value(j,x):
            return ((1-x)*leads[0][j][i]+x*leads[1][j][i])/n
        assert value(0,l)==F(1,4) and value(1,r)==0
        t=(l+r)/2
        assert value(0,t)>F(1,4) and value(1,t)<0
if __name__=="__main__":
    for k in [*range(2,33),64,128,256]:
        verify(k)
    print("Verified 34 strict-order families, 2 to 256 nominated directions.")

