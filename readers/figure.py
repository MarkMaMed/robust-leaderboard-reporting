"""Generate the interval diagram for the two-criterion construction."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':8})
fig,ax=plt.subplots(figsize=(3.28,1.31))
fig.subplots_adjust(left=.18,right=.951,bottom=.32,top=.97)
for i in range(4):
    y=3-i
    ax.hlines(y,0,1,color='#dedede',linewidth=1,zorder=0)
    l=i/4
    r=l+1/8
    ax.add_patch(Rectangle((r,y-.14),1-r,.28,linewidth=0,color='#bfd4e3'))
    ax.add_patch(Rectangle((l,y-.255),r-l,.51,linewidth=0,color='#98380f'))
    ax.plot([l,r],[y,y],'o',markersize=2.55,color='#66290f')
ax.set_xlim(-.014,1.014)
ax.set_ylim(-.56,3.5)
for edge in ax.spines.values():edge.set_visible(False)
ax.set_yticks(range(4),[r'$a_{%d}>b_{%d}$'%(i,i) for i in range(3,-1,-1)])
ax.set_xticks([0,.25,.50,.75,1],['0','.25','.50','.75','1'])
ax.set_xlabel('Weight on criterion 2',labelpad=2.5,fontsize=8)
ax.tick_params(length=0,pad=1)
fig.savefig(Path(sys.argv[1]),metadata={'CreationDate':None,'ModDate':None,'Creator':'Matplotlib'})

