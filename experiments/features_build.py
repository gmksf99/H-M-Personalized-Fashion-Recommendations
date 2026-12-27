"""7단계 실험: 새 피처 7종류를 만들어 저장한다 (구매 고객 15%, 9개 주).

프로젝트 폴더에서 python experiments/features_build.py 로 실행한다. 중간 파일은 data/experiments에 저장한다."""
import sys; sys.path.insert(0, ".")
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd, json, time
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from src.recommend.candidates import build, load, top_per
from src.prepare.data import DATA
from src.prepare.full_data import load_full
OUT=Path("data/experiments")/"feat15"; OUT.mkdir(parents=True,exist_ok=True)
G={}
def init():
    tx,art,cu=load_full(); test=tx.day.max()-6
    tx=tx[tx.day<test]; G.update(tx=tx,art=art,cu=cu,v=test-7)
    small=pd.Index(cu.customer_id).get_indexer(pd.read_csv(DATA/"customers_small.csv",usecols=["customer_id"],dtype=str).customer_id)
    rest=np.setdiff1d(np.unique(tx.c),small); G["buyers"]=np.concatenate([small,np.random.default_rng(1).choice(rest,2*len(small),replace=False)])
    np.save(OUT/f"small.npy",small) if not (OUT/"small.npy").exists() else None
    A=pd.read_csv(DATA/"articles.csv",dtype=str); C=pd.read_csv(DATA/"customers.csv",dtype=str)
    G["A"]=A[["section_no","department_no","graphical_appearance_no","perceived_colour_master_id"]].astype(int)
    G["C"]=pd.DataFrame({"p_fn":C.FN.notna(),"p_active":C.Active.notna(),"p_club":pd.factorize(C.club_member_status,sort=True)[0],
      "p_news":pd.factorize(C.fashion_news_frequency,sort=True)[0]}).astype(float)
    txt=(A.prod_name+" "+A.product_type_name+" "+A.section_name+" "+A.detail_desc.fillna(""))
    G["T"]=normalize(TruncatedSVD(64,random_state=0).fit_transform(TfidfVectorizer(min_df=3,sublinear_tf=True).fit_transform(txt)))
def sims(x,own,V,p):
    r=own.sort_values(["c","day"],ascending=[True,False]).drop_duplicates(["c","a"])
    r=r[r.groupby("c").cumcount()<20]; k=r.groupby("c").cumcount().to_numpy()
    cs=np.sort(x.c.unique()); ri=np.searchsorted(cs,r.c.to_numpy()); xi=np.searchsorted(cs,x.c.to_numpy()); a=x.a.to_numpy()
    prof=np.zeros((len(cs),V.shape[1])); np.add.at(prof,ri,V[r.a.to_numpy()]); prof=normalize(prof)
    has=np.isin(cs,r.c.unique())[xi]
    L=np.full((len(cs),5),-1); m=k<5; L[ri[m],k[m]]=r.a.to_numpy()[m]
    best=np.full(len(x),-1.0)
    for j in range(5):
        b=L[xi,j]; ok=(b>=0)&(b!=a); best[ok]=np.maximum(best[ok],(V[a[ok]]*V[b[ok]]).sum(1))
    x[p+"_mean"]=np.where(has,(V[a]*prof[xi]).sum(1),np.nan); x[p+"_max"]=np.where(has&(best>-1),best,np.nan)
def one(w):
    t0=time.time(); tx,art,cu,A,v=G["tx"],G["art"],G["cu"],G["A"],G["v"]; s=v-7*w
    x,truth,src=build(tx,s,art,cu,buyers=G["buyers"],max_pairs=30); h=tx[tx.day<s]; own=h[h.c.isin(x.c.unique())]; n=len(x); base=[c for c in x if c not in("c","a","label")]
    g={}; 
    def mark(name,before): g[name]=[c for c in x if c not in before]
    b=set(x)
    for d in (1,3,14): x[f"t_b{d}"]=x.a.map(h[h.day>=s-d].groupby("a").c.nunique()).fillna(0)
    x["t_trend3"]=(x.t_b3/3+.2)/(x.item_buyers_7d/7+.2)
    de=pd.Series(art.d.to_numpy()[x.a],index=x.index)
    for d in (7,28): x[f"t_design{d}"]=de.map(h[h.day>=s-d].groupby("d").c.nunique()).fillna(0)
    mark("trend",b); b=set(x)
    for c in G["C"]: x[c]=G["C"][c].to_numpy()[x.c]
    for d in (30,90): x[f"p_n{d}"]=x.c.map(own[own.day>=s-d].groupby("c").size()).fillna(0)
    q=own.groupby("c").day.agg(["min","max","nunique"]); x["p_gap"]=x.c.map((q["max"]-q["min"])/(q["nunique"]-1).replace(0,np.nan))
    mark("person",b); b=set(x)
    o=own[["c","a","day"]].copy()
    for c in A:
        o[c]=A[c].to_numpy()[o.a]; x["k_"+c]=A[c].to_numpy()[x.a]
        sh=(o.groupby(["c",c]).size()/o.groupby("c").size()).rename("k_share_"+c)
        x=x.join(sh,on=["c","k_"+c]); x["k_share_"+c]=x["k_share_"+c].fillna(0)
    mark("attr",b); b=set(x)
    o["product_type_no"]=art.product_type_no.to_numpy()[o.a]
    for c,k in (("section_no","k_section_no"),("department_no","k_department_no"),("product_type_no","product_type_no")):
        x=x.join((s-o.groupby(["c",c]).day.max()).rename("r_ago_"+c),on=["c",k])
        x=x.join(o[o.day>=s-30].groupby(["c",c]).size().rename("r_n30_"+c),on=["c",k]); x["r_n30_"+c]=x["r_n30_"+c].fillna(0)
    mark("recent",b); b=set(x)
    u=h.loc[h.c%4==0,["c","a"]].drop_duplicates(); pop=u.a.value_counts(); wt=1/np.sqrt(u.a.map(pop).to_numpy())
    M=csr_matrix((wt,(u.c,u.a)),shape=(len(cu),len(art)))
    sims(x,own,normalize(TruncatedSVD(64,random_state=0).fit(M).components_.T),"cf")
    mark("cf",b); b=set(x)
    sims(x,own,G["T"],"text"); mark("text",b); b=set(x)
    for k in ("past","color","co","age"): x=x.merge(src[k][["c","a","rank"]].rename(columns={"rank":"s_"+k}),on=["c","a"],how="left")
    ig=art.index_group_no.to_numpy(); z=h.assign(ig=ig[h.a]).groupby(["c","ig"]).size().reset_index(name="n").sort_values(["c","n","ig"],ascending=[True,False,True]).drop_duplicates("c").set_index("c").ig
    hh=h[h.day>=s-14]; seg=hh.assign(z=hh.c.map(z)).groupby(["z","a"]).c.nunique().rename("s_group14")
    x["z"]=x.c.map(z); x=x.join(seg,on=["z","a"]).drop(columns="z"); x["s_group14"]=x.s_group14.fillna(0)
    mark("source",b); assert len(x)==n
    x=x.astype({c:"float32" for c in x if x[c].dtype==np.float64}); x.to_pickle(OUT/f"w{w}.pkl"); truth.to_pickle(OUT/f"t{w}.pkl")
    return w,n,round(time.time()-t0),base,g
if __name__=="__main__":
    t=time.time()
    with Pool(2,init) as p:
        for w,n,sec,base,g in p.imap_unordered(one,range(9),chunksize=1): print(w,n,sec,flush=True)
    g["base"]=base; json.dump(g,open(OUT/"groups.json","w")); print({k:len(v) for k,v in g.items()},round(time.time()-t))
