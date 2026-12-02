"""Regenerate final-only manuscript tables from retained request records."""
from pathlib import Path
import csv,json,statistics
ROOT=Path(__file__).resolve().parents[1]
STAGES=[
 ('T0','Course interpreter + scalar NTAS1 adapter'),
 ('T1','+ scalar TILE operators'),
 ('T2','+ guarded dispatch and contiguous storage'),
 ('T3','+ vector preparation and VNNI pooling'),
 ('T4','+ AMX projections and SIMD epilogue'),
 ('T5','+ input-overlap pipeline'),
 ('T6','+ PGO (frozen deployment)'),
]
summary=[]
for stage,name in STAGES:
 medians=[]
 for r in range(1,4):
  rows=list(csv.DictReader((ROOT/'evidence/ablation'/f'{r}-{stage}.csv').open()))
  assert len(rows)==48
  for i,x in enumerate(rows,1):
   assert int(x['request'])==i and int(x['elapsed_ns'])>0
   assert int(x['pixel_bytes'])==7840000
   assert int(x['compute_read_bytes'])+int(x['reader_read_bytes'])==7840000
   assert int(x['matching_classes'])==10000 and int(x['matching_logits'])==100000
  medians.append(statistics.median(int(x['elapsed_ns']) for x in rows)/1e6)
 summary.append({'stage':stage,'addition':name,'round_medians_ms':medians,'median_ms':statistics.median(medians),'accuracy_percent':96.52,'requests_per_round':48,'warmups_per_round':12})
base=summary[0]['median_ms']
for i,x in enumerate(summary):
 x['speedup_vs_teacher']=base/x['median_ms']
 x['reduction_vs_previous_percent']=None if not i else 100*(1-x['median_ms']/summary[i-1]['median_ms'])
(ROOT/'evidence/ablation-summary.json').write_text(json.dumps(summary,indent=2))
final=summary[-1]['median_ms']
lines=[r'\begin{table*}[t]',r'\caption{Teacher baseline and cumulative extension stages: three rotated-order rounds, each with 12 warm-ups and 48 measured complete requests per stage. All rows achieve 96.52\% accuracy and exact agreement on every score and class. Speedups divide the teacher baseline summary by each stage summary, using the median of three round medians. All speedups are dimensionless; larger is faster. They do not replace the formal score in Table~\ref{tab:final}. Positive $\Delta$ means a reduction from the preceding stage.}',r'\label{tab:ablation}\centering\small',r'\begin{tabularx}{\textwidth}{lXrr}',r'\toprule',r'Stage & Addition & Speedup vs. T0 & $\Delta$ (\%)\\',r'\midrule']
for i,x in enumerate(summary):
 vals=' & '.join(f'{v:.6f}' for v in x['round_medians_ms'])
 delta='--' if not i else f"{x['reduction_vs_previous_percent']:+.2f}"
 lines.append(f"{x['stage']} & {x['addition']} & {x['speedup_vs_teacher']:.2f}x & {delta} "+r'\\')
lines += [r'\bottomrule',r'\end{tabularx}',r'\end{table*}']
(ROOT/'tables/ablation.tex').write_text('\n'.join(lines)+'\n')
a=summary
text=rf'''Introducing scalar TILE operations yields {a[1]['speedup_vs_teacher']:.2f}$\times$ speedup relative to the course interpreter. This transition combines a change in execution granularity with direct input/output binding and removal of intermediate transfers; weight preparation also changes from vector to scalar evaluation. Numerical work moves from repeated scalar guest instructions into the host implementation of a tile operation, so the ratio is not an isolated dispatch speedup. It does not imply a corresponding hardware throughput increase.

Adding guarded dispatch and contiguous storage changes the summary by only {a[2]['reduction_vs_previous_percent']:.2f}\%. Its paired round differences have mixed signs, so this experiment does not establish a robust independent benefit for that bundle. Vector preparation and pooling reduce the summary by {a[3]['reduction_vs_previous_percent']:.2f}\%. AMX projections and the output epilogue then reduce it by {a[4]['reduction_vs_previous_percent']:.2f}\%; at this point file handling is a substantial part of the complete request.

The input-overlap deployment yields a further {a[5]['reduction_vs_previous_percent']:.2f}\% decrease relative to the serial-input matrix stage. This transition bundles queue scheduling with its host request driver. PGO does not improve this experiment: the frozen executable takes approximately {-a[6]['reduction_vs_previous_percent']:.2f}\% longer than its non-PGO pipeline counterpart. We retain the frozen deployment rather than selecting a new endpoint from these test-set comparisons. Across the complete stack, the teacher-to-frozen ratio is {a[6]['speedup_vs_teacher']:.1f}$\times$ under this specific host measurement protocol. Every ratio uses measurements from this comparison alone; the archived formal score is never used to rescale its stage timings.
'''
(ROOT/'tables/ablation-discussion.tex').write_text(text)
print('PASS: 21 ablation groups, 1008 timed requests; all outputs verified.')
print('Teacher-to-frozen ratio:',a[-1]['speedup_vs_teacher'])
