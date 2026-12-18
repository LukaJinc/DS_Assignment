"""Read-only probe of uniting L1, L2 and L3 at the scoring date 2026-01-01 (2026-12-18). Prints a funnel and the gaps at the joins; nothing is saved.
The five chosen L1 segments are recomputed on the 7,392 candidates with the frozen rule definitions (top 10% of the candidate list, shared seeded jitter for ties);
the risk cut (exclude high and very_high) is applied AFTER the segments so that the segment definitions stay the validated ones. Run: python -m src.l3.join_probe
"""
import numpy as np, pandas as pd
from src.l1.config import DIRS, ASOF, SEED
from src.l1.rules.catalogue import crisp_topk
pd.set_option('display.width',200)
sp=pd.read_csv(DIRS['spine']/'spine.csv',parse_dates=['cutoff_date']); sp=sp[sp.cutoff_date==ASOF]
def feat(n,cols):
    d=pd.read_csv(DIRS['features']/f'{n}.csv',parse_dates=['cutoff_date']); d=d[d.cutoff_date==ASOF]; return d[['client_id']+cols].set_index('client_id')
c=sp[sp.status=='candidate'].set_index('client_id')[['status']].join(feat('profile',['income_monthly','tenure_at_cutoff','premium_at_cutoff','risk_category'])).join(feat('lifecycle',['open_any_365d'])).join(feat('holdings_ext',['loan_age_days_oldest']))
n=len(c); cut=np.zeros(n,dtype=object); cut[:]=ASOF; jit=np.random.default_rng(SEED).random(n)
def top10(score): return crisp_topk(score.to_numpy(float),np.array([ASOF]*n),10,jit).astype(bool)   # NaN ranks last
S=pd.DataFrame({'P4':c.premium_at_cutoff.eq(1).to_numpy(),'P1@10':top10(c.income_monthly),'N1@10':top10(-c.tenure_at_cutoff),'L3@10':top10(c.open_any_365d),'C2@10':top10(-c.loan_age_days_oldest)},index=c.index)
c=c.join(S); c['n_seg']=S.sum(axis=1); c['risk_out']=c.risk_category.isin(['high','very_high'])
T=pd.read_csv('data/outputs/l2/l2_client_table.csv',index_col=0)
c=c.join(T[['has_spend','established','short_history','case_gold_v0.01','case_gold_v0.005','exp_extra_spend_12m_2025','months_open_12m_2025','lapsed_amex','annual_spend']],how='left')
print('candidates at 2026-01-01:',n,' (L2 population:',len(T),' lapsed in L2:',int(T.lapsed_amex.sum()),')')
print('\nSEGMENT SIZES (defined on all candidates): ',S.sum().to_dict(),' union',int((c.n_seg>0).sum()))
print('\nFUNNEL')
f=[('all candidates',n)]
a=c[~c.risk_out]; f.append(('after excluding high / very_high risk',len(a)))
b=a[a.n_seg>0]; f.append(('... and in at least one of the five segments',len(b)))
f.append(('... and has debit spend (L2 can describe them)',int(b.has_spend.fillna(False).sum())))
g=b[b.has_spend.fillna(False)]; f.append(("... and Gold pays its fee in at least one reading at 0.01 (not 'none')",int((g['case_gold_v0.01']!='none').sum())))
f.append(("... and 'all' readings at 0.01",int((g['case_gold_v0.01']=='all').sum())))
for k,v in f: print(f'  {v:6d}  {k}')
print('\nSEGMENT SIZE AFTER RISK EXCLUSION:',a[S.columns].sum().to_dict(), '| share of each segment removed by risk:',{k:round(1-a[k].sum()/c[k].sum(),3) for k in S.columns})
print('\nJOIN GAPS among segment members after risk exclusion (share with no L2 uplift estimate = not established or no spend; share short-history):')
for k in S.columns:
    m=a[a[k]]; print(f'  {k}: n={len(m)}  no extra-spend estimate {m.exp_extra_spend_12m_2025.isna().mean():.0%}  short history {m.short_history.fillna(False).mean():.0%}  no spend {(~m.has_spend.fillna(False)).mean():.0%}  premium {m.premium_at_cutoff.mean():.0%}')
print('\nMEMBERS PER NUMBER OF SEGMENTS (after risk):',a.n_seg.value_counts().sort_index().to_dict())
