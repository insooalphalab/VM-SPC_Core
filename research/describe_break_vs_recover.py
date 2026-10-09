"""9.151 서술: 같은 날 이탈 종목 수 vs 같은 날 복귀 종목 수 — 어느 쪽이 가짜 이탈 성적과 연결되는가. 9.148 사건(섹터 없는 종목 포함 3,580건)에 전 종목 일별 이탈 · 복귀 수를 붙인다."""
import sys;sys.path[:0]=['research','core','scenario','vm_predict','stock_track','.']
import pandas as pd,numpy as np,warnings;warnings.filterwarnings('ignore')
import validate_fail_doe_market as m
from universe_all import validation_codes
from box_rules import BOX
from v2_datastore import load_bars; from v2_config import LONG_HISTORY
from validate_compression_regime import regime
nb,nr=pd.Series(dtype=float),pd.Series(dtype=float)
nbl,nrl=[],[]
for code in validation_codes():
    b=load_bars(LONG_HISTORY,code)
    if b is None or len(b)<400: continue
    b=m.clean(b); c=b.close.to_numpy(float); L=b['low'].rolling(BOX).min().shift(1).to_numpy(); idx=b.index
    for t in range(BOX+1,len(c)-1):
        if np.isfinite(L[t]) and c[t]<L[t] and c[t-1]>=L[t-1]:
            nbl.append(idx[t])
            r=next((k for k in range(t+1,min(t+6,len(c))) if c[k]>L[t]),None)
            if r is not None: nrl.append(idx[r])
nb=pd.Series(nbl).value_counts(); nr=pd.Series(nrl).value_counts()
pd.DataFrame({'nb':nb,'nr':nr}).fillna(0).to_csv('results/break_recover_breadth.csv')
ev=m.events(regime()); ev.to_csv('results/break_recover_events.csv',index=False)
print('done',len(ev))
