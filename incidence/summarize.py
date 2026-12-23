from pathlib import Path
import pandas as pd
p=Path(__file__).parent
v=pd.read_csv(p/'matched_views.csv')
print('TOTALS')
print(v.groupby('batch')[['near','full','both','near_only','full_only','neither']].sum())
d=pd.read_csv(p/'matched_directions.csv')
t=pd.read_csv(p/'matched_triples.csv')
r=pd.read_csv(p/'radius_sweep.csv')
for tag in ('cellular_ood_5000','genetic_single_5000','chemical_single_5000','cellular_iid_5000'):
 v1=v[v.tag==tag]
 print('\n'+tag)
 print(r[r.tag==tag].pivot(index='rho', columns='batch',values='affected').to_string())
 dv=d[(d.tag==tag)&(d.batch=='original_near')]
 print('DIRECTIONS by near; full diff below')
 cols=['a','b','near','full','both','near_only_in_view','full_only_in_view','near_sole_direction','equal_original_gap']
 print(dv.sort_values('near',ascending=False)[cols].head(8).to_string(index=False))
 print(dv.sort_values('full',ascending=False)[cols].head(5).to_string(index=False))
 tv=t[(t.tag==tag)&(t.batch=='original_near')]
 cols=['a','b','drop','near','full','near_view_only','near_only_full_below_original_margin','near_only_full_after_positive','near_only_both_fail_conditions','equal_original_gap','equal_retained_gap','metrics','original_gaps','retained_gaps']
 print(tv.sort_values('near',ascending=False)[cols].head(5).to_string(index=False))

