from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#84939e','text.color':'#172e40','axes.labelcolor':'#172e40','xtick.color':'#273e52','ytick.color':'#273e52'})
teal='#00796b';ink='#14395c';red='#b64919';gray='#708392'
df=pd.read_csv('results/audit.csv').iloc[:12];more=pd.read_csv('results/more.csv').iloc[:12]
names=[nm+'   '+sz for nm in ['Context IID','Context OOD','Chemical pair','Chemical single','Genetic pair','Genetic single'] for sz in ('100','5k')]
fig,(ax,ax2)=plt.subplots(1,2,figsize=(7.1,3.45),gridspec_kw={'width_ratios':[1,1.1]})
for a in (ax,ax2):
 a.set_ylim(11.6,-.6);a.grid(axis='x',color='#e2e8eb',lw=.7);a.set_axisbelow(True)
 for i in [1.5,3.5,5.5,7.5,9.5]:a.axhline(i,color='#e2e8eb',lw=.6)
 a.tick_params(length=0)
ax.set_yticks(range(12),names,fontsize=8)
ax2.set_yticks([])
ax.set_xlim(0,1.04);ax.set_xticks([0,.25,.5,.75,1]);ax.xaxis.set_major_formatter(PercentFormatter(1))
y=np.arange(12)
ax.barh(y,df.fail/df.pairs,color='#cbdce4',height=.67,label='Any number')
ax.barh(y,df.one/df.pairs,color=ink,height=.67,label='One withdrawal')
ax.set_title('A   Leads at risk',loc='left',weight='bold',fontsize=10)
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.094),ncol=2,fontsize=7.45,frameon=False,columnspacing=.9,handlelength=1.1)
ax2.set_xlim(-.5,14.6);ax2.set_xticks([0,2,4,6,8,10,12,14])
ax2.hlines(y,df.uniform,df.opt,color='#b9c8cf',lw=2)
for col,color,marker,label in [('uniform',teal,'o','Equal'),('near',red,'^','Near equal'),('opt',ink,'s','All weights')]:
 ax2.scatter(df[col],y,s=27,c=color,marker=marker,label=label,zorder=4)
ax2.set_title('B   Minimum models to retain',loc='left',weight='bold',fontsize=10)
ax2.legend(loc='upper center',bbox_to_anchor=(.5,-.094),ncol=3,fontsize=7.45,frameon=False,columnspacing=.6,handlelength=1)
fig.subplots_adjust(bottom=.16,top=.92,left=.193,right=.98,wspace=.14)
fig.savefig('paper/boards.pdf',bbox_inches='tight',pad_inches=.025)
fig,(l,r)=plt.subplots(1,2,figsize=(7.1,2.57))
z=pd.read_csv('results/coverage.csv')
f=pd.read_csv('results/frontier.csv')
for ax in (l,r):
 ax.grid(color='#e0e8ef',lw=.6);ax.set_axisbelow(True)
 ax.set_xlabel('Share of models retained');ax.set_xticks([0,.25,.5,.75,1]);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_xlim(0,1)
for tag in df.tag:
 d=f[f.tag==tag];l.step(d.cost/d.m,d.ceiling,where='post',color=gray,alpha=.48,lw=.85)
for tag,color,label in [('genetic_single_5000',ink,'Genetic single 5k'),('chemical_combo_100',red,'Chemical pair 100')]:
 d=f[f.tag==tag];l.step(d.cost/d.m,d.ceiling,where='post',color=color,lw=1.7,label=label)
l.axhline(.25,c=teal,ls='--',lw=1)
l.set_ylabel('Largest losable lead');l.set_ylim(bottom=0)
l.legend(fontsize=7.2,frameon=False,loc='upper right')
l.set_title('A   Protect every qualifying lead',loc='left',weight='bold',fontsize=10)
z=z[z.tag.isin(df.tag)&(z.space=='simplex')]
for c,color,ls,label in [('optimal',ink,'-','Exact'),('greedy',teal,'--','Greedy'),('top',red,'-.','Top'),('random',gray,':','Random')]:
 x=np.unique(np.r_[z.k/z.m,0.5])
 y=[]
 for b in x:
    tmp=z[z.k==np.floor(b*z.m+1e-8)]
    y.append(tmp[c].sum()/tmp.N.sum())
 r.step(x,y,where='post',color=color,ls=ls,lw=1.7,label=label)
r.legend(fontsize=7.2,frameon=False,ncol=2,columnspacing=.8,loc='lower right')
r.set_title('B   Report only certified comparisons',loc='left',weight='bold',fontsize=10)
r.set_ylabel('Fraction certified');r.set_ylim(.12,1.04);r.yaxis.set_major_formatter(PercentFormatter(1))
fig.tight_layout(w_pad=1);fig.savefig('paper/coverage.pdf',bbox_inches='tight',pad_inches=.03)
