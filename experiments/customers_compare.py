"""7단계 실험: 학습 고객 15·30·60·100%를 비교한다. features_compare.py와 customers_build.py 다음에 실행한다.

프로젝트 폴더에서 python experiments/customers_compare.py 로 실행한다. 중간 파일은 data/experiments에 저장한다."""
import sys; sys.path.insert(0, ".")
from pathlib import Path
import json,time,numpy as np,pandas as pd,lightgbm as lgb
from src.recommend.baseline import score
from src.recommend.ranker import top12,to_sets
from src.recommend.candidates import ATTRIBUTES
from src.prepare.full_data import load_tables
from src.prepare.data import DATA
H=Path("data/experiments");O=H/"feat100";g=json.load(open(H/"feat15/groups.json"));COLS=g["base"]+g["trend"]+g["recent"]
base=pd.read_pickle(H/"feat15/scores.pkl"); n=len(load_tables()[1])
first=np.concatenate([np.unique(pd.read_pickle(H/f"feat15/w{w}.pkl").c) for w in range(9)]); first=np.unique(first)
u=np.random.default_rng(3).random(n); u=.15+.85*u; u[first]=0   # 2차의 15% 고객은 항상 포함
P=dict(objective="lambdarank",learning_rate=.05,num_leaves=31,min_child_samples=100,subsample=.8,subsample_freq=1,colsample_bytree=.8,
  seed=42,num_threads=10,deterministic=True,force_row_wise=True,verbose=-1)
R={};t=time.time()
for f in (.15,.3,.6,1.):
    for e in range(3):
        X=[];Y=[];grp=[]
        for w in range(e+6,e,-1):
            C=np.load(O/f"C{w}.npy",mmap_mode="r")[:,0]; m=u[C]<=f
            X.append(np.load(O/f"X{w}.npy",mmap_mode="r")[m]); Y.append(np.load(O/f"Y{w}.npy")[m]); c=C[m]
            grp.append(np.diff(np.flatnonzero(np.r_[True,c[1:]!=c[:-1],True])))
        N=sum(map(len,X)); D=np.empty((N,len(COLS)),"float32"); i=0
        while X: q=X.pop(0); D[i:i+len(q)]=q; i+=len(q); del q
        ds=lgb.Dataset(D,np.concatenate(Y),group=np.concatenate(grp),feature_name=COLS,categorical_feature=ATTRIBUTES,params=P); ds.construct(); del D
        m=lgb.train(P,ds,200); del ds
        x=pd.read_pickle(H/f"feat15/w{e}.pkl"); s=score(top12(x,m.predict(x[COLS])),to_sets(pd.read_pickle(H/f"feat15/t{e}.pkl"))); del x
        R[f,e]=s; print(f,e,f"{N:,}rows",round(s["MAP@12"].mean(),5),round(time.time()-t),flush=True)
    pd.to_pickle(R,O/"scores.pkl")
rng=np.random.default_rng(0)
def diff(A,B):
    a=pd.concat([A[e]["MAP@12"]-B[e]["MAP@12"] for e in range(3)]).groupby(level=0).agg(["sum","size"]).to_numpy()
    b=[(lambda q:q[:,0].sum()/q[:,1].sum())(a[rng.integers(0,len(a),len(a))]) for _ in range(1000)]
    return f"{a[:,0].sum()/a[:,1].sum():+.5f} [{np.percentile(b,2.5):+.5f},{np.percentile(b,97.5):+.5f}]"
S={"old5%":[base[e,"train5%"] for e in range(3)],"old15%":[base[e,"base"] for e in range(3)],**{f"new{f:.0%}":[R[f,e] for e in range(3)] for f in (.15,.3,.6,1.)}}
for k,v in S.items(): print(k,*[f"{q['MAP@12'].mean():.5f}" for q in v],f"mean {np.mean([q['MAP@12'].mean() for q in v]):.5f} recall {np.mean([q['Recall@12'].mean() for q in v]):.5f} | vs old15% {diff(v,S['old15%'])} | vs new15% {diff(v,S['new15%'])}")
