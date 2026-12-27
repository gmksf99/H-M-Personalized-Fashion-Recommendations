"""7단계 실험: 전체 구매 고객의 학습 자료를 만든다 (8개 주). features_build.py 다음에 실행한다.

프로젝트 폴더에서 python experiments/customers_build.py 로 실행한다. 중간 파일은 data/experiments에 저장한다."""
import sys; sys.path.insert(0, ".")
from pathlib import Path
from multiprocessing import Pool
import numpy as np,pandas as pd,json,time
from src.recommend.candidates import shared_stats,candidates_for
from src.prepare.full_data import load_full
from src.prepare.data import DATA
H=Path("data/experiments"); O=H/"feat100"; O.mkdir(parents=True,exist_ok=True); g=json.load(open(H/"feat15/groups.json")); COLS=g["base"]+g["trend"]+g["recent"]; G={}
def init():
    tx,art,cu=load_full(); test=tx.day.max()-6
    A=pd.read_csv(DATA/"articles.csv",dtype=str)[["section_no","department_no"]].astype(int)
    G.update(tx=tx[tx.day<test],art=art,cu=cu,v=test-7,A=A)
def one(w):
    t0=time.time(); tx,art,cu,A=G["tx"],G["art"],G["cu"],G["A"]; s=G["v"]-7*w
    truth=tx.loc[(tx.day>=s)&(tx.day<s+7),["c","a"]].drop_duplicates(); T=np.sort(truth.c.unique())
    h=tx[tx.day<s]; st=shared_stats(h,s,art,cu,30)
    ib={d:h[h.day>=s-d].groupby("a").c.nunique() for d in (1,3,14)}; db={d:h[h.day>=s-d].groupby("d").c.nunique() for d in (7,28)}
    hown=h[h.c.isin(T)]; del h; X=[];C=[];Y=[]
    for i in range(0,len(T),12000):
        t=T[i:i+12000]; own=hown[hown.c.isin(t)]
        x,_=candidates_for(own,st,s,t,art,cu)
        x=x.merge(truth.assign(label=1),on=["c","a"],how="left"); x["label"]=x.label.fillna(0).astype(int)
        x=x[x.groupby("c").label.transform("max")==1].reset_index(drop=True)
        for d in ib: x[f"t_b{d}"]=x.a.map(ib[d]).fillna(0)
        x["t_trend3"]=(x.t_b3/3+.2)/(x.item_buyers_7d/7+.2)
        de=pd.Series(art.d.to_numpy()[x.a],index=x.index)
        for d in db: x[f"t_design{d}"]=de.map(db[d]).fillna(0)
        o=own[["c","a","day"]].copy(); o["product_type_no"]=art.product_type_no.to_numpy()[o.a]
        for c in A: o[c]=A[c].to_numpy()[o.a]; x["k_"+c]=A[c].to_numpy()[x.a]
        for c,k in (("section_no","k_section_no"),("department_no","k_department_no"),("product_type_no","product_type_no")):
            x=x.join((s-o.groupby(["c",c]).day.max()).rename("r_ago_"+c),on=["c",k])
            x=x.join(o[o.day>=s-30].groupby(["c",c]).size().rename("r_n30_"+c),on=["c",k]); x["r_n30_"+c]=x["r_n30_"+c].fillna(0)
        X.append(x[COLS].to_numpy("float32")); C.append(x[["c","a"]].to_numpy("int32")); Y.append(x.label.to_numpy("int8"))
    X=np.concatenate(X);C=np.concatenate(C);Y=np.concatenate(Y)
    np.save(O/f"X{w}.npy",X);np.save(O/f"C{w}.npy",C);np.save(O/f"Y{w}.npy",Y)
    # 2차에서 만든 피처와 같은지 확인
    msg=""
    if w==1:
        r=pd.read_pickle(H/"feat15/w1.pkl"); r=r[r.groupby("c").label.transform("max")==1]
        m=np.isin(C[:,0],r.c.unique()); assert (C[m]==r[["c","a"]].to_numpy()).all()
        bad=[c for j,c in enumerate(COLS) if not np.allclose(X[m,j],r[c].to_numpy("float32"),rtol=1e-4,equal_nan=True)]; msg=f"mismatch {bad}"
    return w,len(T),len(X),round(time.time()-t0),msg
if __name__=="__main__":
    with Pool(2,init) as p:
        for r in p.imap_unordered(one,range(1,9),chunksize=1): print(*r,flush=True)
