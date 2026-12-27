"""7단계 실험: 새 피처를 한 종류씩 넣어 검증 주 3개에서 비교한다. features_build.py 다음에 실행한다.

프로젝트 폴더에서 python experiments/features_compare.py 로 실행한다. 중간 파일은 data/experiments에 저장한다."""
import sys; sys.path.insert(0, ".")
from pathlib import Path
from multiprocessing import Pool
import json,time,numpy as np,pandas as pd,lightgbm as lgb
from src.recommend.baseline import score
from src.recommend.ranker import top12,to_sets
from src.recommend.candidates import ATTRIBUTES
O=Path("data/experiments")/"feat15"; G=json.load(open(O/"groups.json"))
SM=np.load(O/"small.npy")
names=[k for k in G if k!="base"]
V={"base":[],"train5%":[],"seed2":[],**{k:[k] for k in names},"all":names}
def run(job):
    e,v=job; cols=G["base"]+[c for k in V[v] for c in G[k]]; parts=[]
    for w in range(e+6,e,-1):
        d=pd.read_pickle(O/f"w{w}.pkl"); d=d[d.c.isin(SM)] if v=="train5%" else d; d=d[d.groupby("c").label.transform("max")==1]
        parts.append(d[["c","label"]+cols].astype({c:"float32" for c in cols if c not in ATTRIBUTES}).assign(week=w))
    d=pd.concat(parts,ignore_index=True); del parts
    grp=d.groupby(["week","c"],sort=False).size().to_numpy()
    cat=ATTRIBUTES+[c for c in cols if c in("k_section_no","k_department_no","k_graphical_appearance_no","k_perceived_colour_master_id")]
    m=lgb.LGBMRanker(objective="lambdarank",n_estimators=200,learning_rate=.05,num_leaves=31,min_child_samples=100,subsample=.8,subsample_freq=1,
      colsample_bytree=.8,random_state=7 if v=="seed2" else 42,n_jobs=4,deterministic=True,force_row_wise=True,verbose=-1)
    m.fit(d[cols],d.label,group=grp,categorical_feature=cat); del d
    x=pd.read_pickle(O/f"w{e}.pkl"); s=score(top12(x,m.predict(x[cols])),to_sets(pd.read_pickle(O/f"t{e}.pkl")))
    imp=pd.Series(m.booster_.feature_importance("gain"),cols) if v=="all" else None
    return e,v,s,imp
if __name__=="__main__":
    t=time.time(); R={}; I=[]
    with Pool(3) as p:
        for e,v,s,imp in p.imap_unordered(run,[(e,v) for v in V for e in range(3)],chunksize=1):
            R[e,v]=s; print(e,v,round(s["MAP@12"].mean(),5),round(time.time()-t),flush=True)
            if imp is not None: I.append(imp/imp.sum()*100)
    pd.to_pickle(R,O/"scores.pkl"); rng=np.random.default_rng(0)
    print("variant  w0 w1 w2 mean  recall | diff [95%]")
    for v in V:
        w=[R[e,v]["MAP@12"].mean() for e in range(3)]
        a=pd.concat([R[e,v]["MAP@12"]-R[e,"base"]["MAP@12"] for e in range(3)]); a=a.groupby(level=0).agg(["sum","size"]).to_numpy()
        b=[(lambda q:q[:,0].sum()/q[:,1].sum())(a[rng.integers(0,len(a),len(a))]) for _ in range(1000)]
        print(f"{v:8}",*[f"{q:.5f}" for q in w],f"{np.mean(w):.5f} {np.mean([R[e,v]['Recall@12'].mean() for e in range(3)]):.5f} | {a[:,0].sum()/a[:,1].sum():+.5f} [{np.percentile(b,2.5):+.5f},{np.percentile(b,97.5):+.5f}]")
    print(pd.concat(I,axis=1).mean(axis=1).sort_values(ascending=False).head(20).round(1).to_string())
