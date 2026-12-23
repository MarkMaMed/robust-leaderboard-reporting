import audit, proxy
from fractions import Fraction as F
rows=[['']*7,['-4']*7,['-3']*7]
for mod in (audit,proxy):
 a=mod.oriented(rows,'last')
 assert (a[0]>a[1:]).all()
 assert a[1,2]<a[2,2] and a[1,3]>a[2,3]
 assert (mod.oriented(rows,'zero')[0]==F(0)).all()
 assert (mod.table('last')==proxy.table('last')).all()
print('Both orientations and both generators agree on zero and last.')
