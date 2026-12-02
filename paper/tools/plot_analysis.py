"""Rebuild publication figures from the unchanged CSV evidence.
Requires matplotlib and numpy; the manuscript itself needs only LaTeX.
"""
from pathlib import Path
import csv,json,statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
R=Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
BLUE='#2878A6'; GREEN='#428868'; ORANGE='#C65C27'; RED='#B9424A'; GRAY='#57606A'
stages=[f'T{i}' for i in range(7)]
rounds=np.array([[statistics.median(int(x['elapsed_ns']) for x in csv.DictReader((R/'evidence/ablation'/f'{r}-{s}.csv').open())) for s in stages] for r in range(1,4)],float)
med=np.median(rounds,axis=0);speed=med[0]/med
paired=rounds[:,0,None]/rounds
reductions=100*(1-med[1:]/med[:-1]);paired_reductions=100*(1-rounds[:,1:]/rounds[:,:-1])
fig,(ax,bx)=plt.subplots(1,2,figsize=(7.2,3.15),layout='constrained',gridspec_kw={'width_ratios':[1.1,1]})
colors=[GRAY]+[BLUE]*5+[ORANGE]
ax.bar(stages,speed,color=colors,width=.63,zorder=2)
for i in range(3):ax.scatter(np.arange(7)+(i-1)*.12,paired[i],s=10,facecolors='white',edgecolors='#222222',linewidths=.6,zorder=4,label='Round summaries' if i==0 else None)
for i,v in enumerate(speed): ax.text(i,v*(2.1 if i==5 else 1.32),f'{v:.1f}×' if v>=100 else f'{v:.2f}×',ha='center',va='bottom',fontsize=6.8)
ax.set_yscale('log');ax.set_ylim(.65,4500);ax.set_yticks([1,10,100,1000],['1×','10×','100×','1000×'])
ax.set_ylabel('Speedup over teacher baseline (log scale)');ax.set_xlabel('Cumulative stage (see Table 3)');ax.set_title('(a) Complete-stack acceleration',loc='left');ax.grid(axis='y',alpha=.2,zorder=0);ax.legend(loc='upper left',frameon=False)
labels=['T1: scalar TILE','T2: dispatch + memory','T3: vector preparation','T4: AMX + epilogue','T5: input overlap','T6: PGO']
y=np.arange(6);bx.barh(y,reductions,color=[GREEN if x>=0 else RED for x in reductions],height=.55,zorder=2)
for i in range(3):bx.scatter(paired_reductions[i],y+(i-1)*.10,s=10,facecolors='white',edgecolors='#222222',linewidths=.6,zorder=4)
for i,v in enumerate(reductions):bx.text(max(v,0)+2,i,f'{v:+.2f}%',va='center',fontsize=7)
bx.set_yticks(y,labels);bx.invert_yaxis();bx.set_xlim(-10,116);bx.set_xticks([0,25,50,75,100]);bx.axvline(0,color=GRAY,lw=.8);bx.grid(axis='x',alpha=.2);bx.set_xlabel('Time reduction from preceding stage (%)');bx.set_title('(b) Incremental effect of each bundle',loc='left')
fig.savefig(R/'figures/04-ablation-analysis.pdf');fig.savefig(R/'figures/04-ablation-analysis.png',dpi=220);plt.close(fig)

ns=sorted(int(x['elapsed_ns']) for x in csv.DictReader((R/'evidence/final-requests.csv').open()));assert len(ns)==10000
x=np.array(ns)/1e6;score=statistics.mean(ns[:1000])/1e6;median=statistics.median(ns)/1e6
assert abs(score-0.462971037)<1e-12
hi=.60;overflow=int(np.count_nonzero(x>hi));lo=.461
fig,(ax,bx)=plt.subplots(1,2,figsize=(7.2,3.1),layout='constrained')
bins=np.linspace(lo,hi,65)
ax.hist(x,bins=bins,weights=np.ones(len(x))*100/len(x),color=BLUE,edgecolor='white',linewidth=.25)
ax.axvline(score,color=ORANGE,lw=1.2,label=f'Formal score: {score:.9f} ms')
ax.axvline(median,color=GREEN,lw=1.1,ls='--',label=f'Median: {median:.7f} ms')
ax.set_xlim(lo,hi);ax.set_xlabel('Complete-request time (ms / 10,000 images)');ax.set_ylabel('All measured requests (%)');ax.set_title('(a) Main latency distribution',loc='left');ax.legend(loc='upper right',frameon=False)
ax.text(.97,.70,f'{overflow} / 10,000 requests > 0.60 ms\nShown in the full-range CDF →',transform=ax.transAxes,ha='right',va='top',fontsize=7,color=GRAY);ax.grid(axis='y',alpha=.18)
y=np.arange(1,len(x)+1)*100/len(x);bx.step(x,y,where='post',color=BLUE,lw=1.4)
for percentile in [50,95,99]:
 v=median if percentile==50 else x[int(len(x)*percentile/100)-1]
 label=f'Median: {v:.7f} ms' if percentile==50 else f'P{percentile}: {v:.6f} ms'
 bx.scatter([v],[percentile],s=18,zorder=3,label=label)
bx.set_xscale('log');bx.set_xlim(.44,55);bx.set_ylim(0,102);bx.set_xticks([.5,1,5,10,50],['0.5','1','5','10','50']);bx.set_yticks([0,25,50,75,100]);bx.grid(alpha=.18);bx.set_xlabel('Complete-request time (ms, log scale)');bx.set_ylabel('Cumulative requests (%)');bx.set_title('(b) Full distribution, including the tail',loc='left');bx.legend(loc='lower right',frameon=False)
bx.text(.97,.50,f'Maximum: {x[-1]:.6f} ms\nAll 10,000 requests retained',transform=bx.transAxes,ha='right',fontsize=7,color=GRAY)
fig.savefig(R/'figures/05-latency-distribution.pdf');fig.savefig(R/'figures/05-latency-distribution.png',dpi=220);plt.close(fig)
summary={'stages':stages,'speedup_vs_teacher':speed.tolist(),'stage_reduction_percent':reductions.tolist(),'round_speedup_vs_teacher':paired.tolist(),'round_reduction_percent':paired_reductions.tolist(),'histogram_max_ms':hi,'histogram_overflow_count':overflow,'formal_score_ms':score,'median_ms':median,'requests':len(ns),'maximum_ms':float(x[-1])}
(R/'evidence/analysis-figures.json').write_text(json.dumps(summary,indent=2)+'\n')
print('PASS: plotted 7 stages / 3 rounds and all 10,000 final requests; histogram overflow:',overflow)
