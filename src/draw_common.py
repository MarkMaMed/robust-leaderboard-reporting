"""Render the joint-placement example and count comparison from the validated tables."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
import csv
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':8,'mathtext.fontset':'dejavusans'})
root=Path(__file__).resolve().parents[1]
with (root/'entrant'/'relaxed_totals.csv').open() as f:
 data=[r for r in csv.DictReader(f) if r['space']=='simplex']
navy='#18283d';blue='#166a94';teal='#087965';grey='#52677c';orange='#aa4a1c';grid='#d7e0e7'
fig=plt.figure(figsize=(6.74,1.90))
a=fig.add_axes([0,0,1,1]);a.set(xlim=(0,674),ylim=(0,190));a.axis('off')
def label(x,y,t,c=navy,s=8,w='normal',ha='left'):
 a.text(x,y,t,color=c,fontsize=s,va='center',ha=ha,weight=w)
def line(x1,y1,x2,y2,c=grid,lw=.8,z=1,style='-'):
 a.plot([x1,x2],[y1,y2],lw=lw,color=c,ls=style,zorder=z,solid_capstyle='round')
label(5,177,'A   One case, one position',s=8.7,w='bold')
label(259,177,'B   Gap changes',s=8.7,w='bold')
label(425,177,'C   Reportable comparisons',s=8.7,w='bold')
for x in (244,411):line(x,10,x,185)
label(5,150,'Best',grey,7.4)
label(227,150,'Worst',grey,7.4,ha='right')
line(42,150,180,150)
a.add_patch(FancyArrowPatch((170,150),(181,150),color=grey,arrowstyle='-|>',mutation_scale=8,lw=.75))
for x,name in zip((24,84,144,204),('b','a','d','c')):
 a.scatter(x,113,s=272,facecolor='#edf2f7',edgecolor='#b9c9d8',linewidth=.75)
 label(x,113,'$'+name+'$',navy,10,'bold','center')
for x,col,cl in [(54,blue,'$a$ over $b$'),(174,teal,'$c$ over $d$')]:
 line(x,132,x,78,col,1.5)
 a.scatter(x,113,s=32,c=col,marker='D',zorder=3)
 label(x,60,cl,col,8.2,'bold','center')
 label(x,39,'loses one rank',grey,7,ha='center')
label(114,12,'Only one gap can shrink here.',navy,7.5,'normal','center')
for x in (285,369):line(x,56,x,133,grid,1,style='--')
for y in (56,133):line(285,y,369,y,grid,1,style='--')
a.scatter([285,369,369],[133,56,133],s=38,color=[blue,teal,grey],zorder=3)
a.scatter([285],[56],s=50,color=orange,marker='x',lw=1.7,zorder=3)
for x,y,txt,col in [(285,150,'(−1, 0)',blue),(369,150,'(0, 0)',grey),(285,36,'(−1, −1)',orange),(369,36,'(0, −1)',teal)]:
 label(x,y,txt,col,7.7,'bold','center')
label(327,12,'×   Incompatible cuts',orange,7.7,'normal','center')
for y,r,t in zip((123,53),data,('One entrant','One entrant and one exit')):
 assert r['policy']==('addition' if y==123 else 'both')
 label(425,y+23,t,navy,7.6,'bold')
 for off,key,col,name in ((0,'relaxed_one',grey,'Separate'),(-21,'exact_one',teal,'Shared')):
  v=int(r[key]);width=132*v/410
  label(425,y+off,name,col,7.4)
  a.add_patch(Rectangle((487,y+off-6),width,12,facecolor=col,edgecolor='none'))
  label(494+width,y+off,str(v),col,7.9,'bold')
label(425,7,'Same weights in both comparisons',grey,7)
fig.savefig(root/'paper'/'common.pdf',metadata={'CreationDate':None,'ModDate':None})
