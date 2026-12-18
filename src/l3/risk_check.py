"""Exploratory check of the claim 'risk category is the main filter' (2026-12-17). Prints; nothing is saved. Run: python -m src.l3.risk_check
Part 1: opening rate by risk, adjusted lift, share of openers lost by an exclusion, retention by risk within premium, risk mix of Amex and Platinum
        cards, income / premium / spend by risk, share of the L2 value proxy.
Part 2: the same adjusted lift after also holding income (tercile within month) fixed. Months 2024-01 to 2025-11 only; December is not used.
"""
import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd
from src.l1.config import DIRS, SEED
from src.l1 import clean
from src.l2 import retention, common
pd.set_option('display.width',200)
sp=pd.read_csv(DIRS['spine']/'spine.csv',parse_dates=['cutoff_date']); lab=pd.read_csv(DIRS['labels']/'label_next_month.csv',parse_dates=['cutoff_date'])
pf=pd.read_csv(DIRS['features']/'profile.csv',parse_dates=['cutoff_date'])
d=sp[sp.status=='candidate'][['client_id','cutoff_date']].merge(lab[['client_id','cutoff_date','target']],on=['client_id','cutoff_date']).merge(pf[['client_id','cutoff_date','risk_category','tenure_at_cutoff','premium_at_cutoff','income_monthly']],on=['client_id','cutoff_date'])
d['y']=(d.target!='none').astype(int)
print('candidate rows',len(d),'openers',int(d.y.sum()),'cutoffs',d.cutoff_date.nunique(),d.cutoff_date.max().date())
order=['very_low','low','medium','high','very_high']
g=d.groupby('risk_category').y.agg(['sum','size','mean']).reindex(order); g['lift']=g['mean']/d.y.mean(); print('\n[1] opening rate by risk (all months)'); print(g.round(4))
# adjusted for month x tenure band x premium
d['band']=pd.cut(d.tenure_at_cutoff,[-1e9,6,12,24,1e9],labels=['<=6','6-12','12-24','>24'])
d['exp']=d.groupby(['cutoff_date','band','premium_at_cutoff'],observed=True).y.transform('mean')
a=d.groupby('risk_category').agg(obs=('y','sum'),exp=('exp','sum')).reindex(order); a['adj_lift']=a.obs/a.exp
# client bootstrap for adjusted lift
rng=np.random.default_rng(SEED); cl=d.client_id.unique(); byc={k:v for k,v in d.groupby('client_id')}
B=[]
for _ in range(150):
    s=pd.concat([byc[c] for c in rng.choice(cl,len(cl))]); x=s.groupby('risk_category').agg(o=('y','sum'),e=('exp','sum')).reindex(order); B.append((x.o/x.e).values)
B=np.array(B); a['lo']=np.quantile(B,.025,axis=0); a['hi']=np.quantile(B,.975,axis=0)
print('\n[2] adjusted for month x tenure band x premium'); print(a.round(3))
# share of openers & candidates in high+very_high
hr=d.risk_category.isin(['high','very_high']); print('\n[3] high/very_high: share of candidate rows',round(hr.mean(),3),' share of openers',round(d.y[hr].sum()/d.y.sum(),3))
for ex,name in ((['very_high'],'exclude very_high'),(['high','very_high'],'exclude high+very_high'),(['medium','high','very_high'],'exclude medium+')):
    m=d.risk_category.isin(ex); print(f'  {name}: removes {m.mean():.1%} of rows and {d.y[m].sum()/d.y.sum():.1%} of openers; opening rate of the remaining {d.y[~m].mean():.4f} vs {d.y.mean():.4f}')
# 4 retention by risk within premium at opening
a_=retention.cards()
print('\n[4] 12-month survival by risk3 x premium_open (pooled / 2025 cohort)')
for nm,s_ in (('pooled',a_),('2025',a_[a_.start>='2025-01-01'])):
    for pr in (0,1):
        out=[]
        for rk in ('low','medium','high'):
            x=s_[(s_.premium_open==pr)&(s_.risk3==rk)]
            if len(x)>=30: r=retention.summarise(x,draws=60); out.append(f'{rk}: n={len(x)} S365={r["surv_365d"]:.2f} [{r["surv_365d_lo"]:.2f},{r["surv_365d_hi"]:.2f}] months={r["months_alive_in_12m"]:.1f}')
            else: out.append(f'{rk}: n={len(x)}')
        print(nm,'premium',pr,' | '.join(out))
# 5 selection into holders and Platinum by risk
c=clean.load_clients().set_index('client_id'); h=a_.drop_duplicates('client_id')
print('\n[5] risk mix: all clients vs amex cards 2023+ vs Platinum cards')
print(pd.DataFrame({'all clients':c.risk_category.value_counts(normalize=True),'amex 2023+':h.risk_category.value_counts(normalize=True),'platinum':h[h.card=='amex_platinum'].risk_category.value_counts(normalize=True)}).reindex(order).round(3))
print('platinum share of cards by risk:',h.groupby('risk_category').apply(lambda x:(x.card=='amex_platinum').mean()).reindex(order).round(3).to_dict())
# 6 risk vs income, premium, spend in L2 table
T=pd.read_csv('data/outputs/l2/l2_client_table.csv',index_col=0); Ds=T[T.has_spend]
print('\n[6] L2 population with spend, by risk'); print(Ds.groupby('risk_category').agg(n=('age','size'),median_income=('income_monthly','median'),premium=('premium','mean'),median_annual_spend=('annual_spend','median'),median_tenure=('tenure_months','median')).reindex(order).round(2))
print('lapsed share by risk:',T.groupby('risk_category').lapsed_amex.mean().reindex(order).round(3).to_dict())
# 7 uplift of spend by risk among openers? (small) skip; share of expected-extra-spend in high risk
e=T[T.exp_extra_spend_12m_2025.notna()]; print('\n[7] share of expected extra spend (2025 planning case) from high+very_high:',round(e.exp_extra_spend_12m_2025[e.risk_category.isin(['high','very_high'])].sum()/e.exp_extra_spend_12m_2025.sum(),3),' share of clients',round(e.risk_category.isin(['high','very_high']).mean(),3))

print('\n=== PART 2: risk lift with income held fixed ===')
import numpy as np, pandas as pd
from src.l1.config import DIRS, SEED
sp=pd.read_csv(DIRS['spine']/'spine.csv',parse_dates=['cutoff_date']); lab=pd.read_csv(DIRS['labels']/'label_next_month.csv',parse_dates=['cutoff_date'])
pf=pd.read_csv(DIRS['features']/'profile.csv',parse_dates=['cutoff_date'])
d=sp[sp.status=='candidate'][['client_id','cutoff_date']].merge(lab[['client_id','cutoff_date','target']],on=['client_id','cutoff_date']).merge(pf[['client_id','cutoff_date','risk_category','tenure_at_cutoff','premium_at_cutoff','income_monthly']],on=['client_id','cutoff_date'])
d['y']=(d.target!='none').astype(int); order=['very_low','low','medium','high','very_high']
d['band']=pd.cut(d.tenure_at_cutoff,[-1e9,6,12,24,1e9],labels=['<=6','6-12','12-24','>24'])
d['inc3']=d.groupby('cutoff_date').income_monthly.transform(lambda x: pd.qcut(x,3,labels=False,duplicates='drop'))
res={}
for name,keys in (('month x tenure x premium',['cutoff_date','band','premium_at_cutoff']),('+ income tercile',['cutoff_date','band','premium_at_cutoff','inc3'])):
    d['e']=d.groupby(keys,observed=True).y.transform('mean')
    rng=np.random.default_rng(SEED); cl=d.client_id.unique(); byc={k:v for k,v in d.groupby('client_id')}; B=[]
    for _ in range(150):
        s=pd.concat([byc[c] for c in rng.choice(cl,len(cl))]); x=s.groupby('risk_category').agg(o=('y','sum'),e=('e','sum')).reindex(order); B.append((x.o/x.e).values)
    B=np.array(B); a=d.groupby('risk_category').agg(o=('y','sum'),e=('e','sum')).reindex(order)
    res[name]=pd.DataFrame({'lift':(a.o/a.e).round(2),'low':np.quantile(B,.025,axis=0).round(2),'high':np.quantile(B,.975,axis=0).round(2)})
print(pd.concat(res,axis=1))
# risk x income tercile opening rates
print(d.groupby(['inc3','risk_category']).y.mean().unstack().reindex(columns=order).round(4))
# top-N concentration: capture of openers in best-risk 20% (very_low) vs newest 20%
for nm,m in (('very_low (≈30% of rows)',d.risk_category=='very_low'),('very_low+low (≈62%)',d.risk_category.isin(['very_low','low']))):
    print(nm,'share of rows',round(m.mean(),3),'share of openers',round(d.y[m].sum()/d.y.sum(),3))
