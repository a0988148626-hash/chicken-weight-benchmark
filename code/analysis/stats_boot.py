import numpy as np, pandas as pd, json
from PIL import Image
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, GroupKFold
import os; W=os.path.join(os.environ.get("CWB_WORKDIR","/home/user/work"),""); Tk=os.path.join(os.environ.get("CWB_TURKEY","/home/user/turkey"),"")
B=5000; rng=np.random.RandomState(0); out={}
def ape(t,p): return np.abs(p-t)/t*100
def cboot(groups,vals_dict,pairs,B=B):
    """cluster bootstrap over groups; vals_dict: name->per-row error array; returns CI of mean for each pair (a,b): mean(a)-mean(b)"""
    ug,inv=np.unique(groups,return_inverse=True); n=len(ug)
    sums={k:np.bincount(inv,weights=v,minlength=n) for k,v in vals_dict.items()}; cnt=np.bincount(inv,minlength=n).astype(float)
    res={k:[] for k in list(vals_dict)+[p for p in pairs]}
    for _ in range(B):
        s=rng.randint(0,n,n); c=cnt[s].sum()
        m={k:sums[k][s].sum()/c for k in vals_dict}
        for k in vals_dict: res[k].append(m[k])
        for p in pairs: res[p].append(m[p[0]]-m[p[1]])
    R={}
    for k,v in res.items():
        v=np.array(v); R[k]=(float(np.percentile(v,2.5)),float(np.percentile(v,97.5)),float((v<0).mean()),float((v>0).mean()))
    return R
def load(f): z=np.load(f); return z["y_true"].astype(float),z["y_pred"].astype(float),z["idx"]
# ---------- A. weight regression, scale-excluded subset (pooled 3 seeds) ----------
df=pd.read_csv(W+"data_hf/labels.csv"); y=df.weight.values.astype(float); g=df.weight.values
sc=np.load(W+"scale_score.npy"); keep=sc<0.25; F=np.load(W+"feats_resnet50.npy")
T=[];PF=[];PS=[];PM=[];PR=[];G=[]
for s in range(3):
    t,pf,i=load(W+f"pred_seed{s}.npz"); _,ps,i2=load(W+f"pred_segbox_seed{s}.npz"); _,pm,i3=load(W+f"pred_segmask_seed{s}.npz")
    assert (i==i2).all() and (i==i3).all()
    kidx=np.where(keep)[0]; gk=g[kidx]; ug=np.unique(gk); r=np.random.RandomState(s); te_g=set(r.choice(ug,int(len(ug)*0.2),replace=False)); te=np.array([v in te_g for v in gk]); tr=~te
    assert np.array_equal(kidx[te],i)
    m=make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(0,4,9))).fit(F[kidx[tr]],np.log(y[kidx[tr]])); pr=np.exp(m.predict(F[kidx[te]]))
    T+=list(t);PF+=list(pf);PS+=list(ps);PM+=list(pm);PR+=list(pr);G+=list(t)
T,PF,PS,PM,PR,G=map(np.array,(T,PF,PS,PM,PR,G))
for metric,fn in (("MAPE",lambda p:ape(T,p)),("MAE",lambda p:np.abs(p-T))):
    vals={"Ridge":fn(PR),"FT":fn(PF),"SegBox":fn(PS),"SegMask":fn(PM)}
    pairs=[("FT","Ridge"),("SegBox","FT"),("SegMask","FT"),("SegMask","SegBox")]
    R=cboot(G,vals,pairs); out[f"A_{metric}"]={str(k):v for k,v in R.items()}
    print("A",metric,"n=",len(T),"clusters",len(np.unique(G)))
    for k,v in R.items(): print("   ",k,"%.1f–%.1f"%(v[0],v[1]),"P(<0)=%.3f"%v[2] if isinstance(k,tuple) else "")
# ---------- B. all-data (no scale exclusion) ----------
T2=[];A1=[];A2=[]
for s in range(3):
    t,pf,i=load(W+f"pred_allfull_seed{s}.npz"); _,pm,i2=load(W+f"pred_allmask_seed{s}.npz"); assert (i==i2).all(); T2+=list(t);A1+=list(pf);A2+=list(pm)
T2,A1,A2=map(np.array,(T2,A1,A2))
for metric,fn in (("MAPE",lambda p:ape(T2,p)),("MAE",lambda p:np.abs(p-T2))):
    R=cboot(T2,{"Full":fn(A1),"Mask":fn(A2)},[("Mask","Full")]); out[f"B_{metric}"]={str(k):v for k,v in R.items()}
    print("B",metric,{str(k):("%.1f–%.1f"%(v[0],v[1])) for k,v in R.items()})
# ---------- C. leakage decomposition on frozen ResNet50 + Ridge (all 4761) ----------
A=np.load(W+"imgs224.npy",mmap_mode="r"); n=len(y)
def feat(a):
    q=np.asarray(Image.fromarray(np.asarray(a)).convert("L").resize((16,16),Image.BILINEAR),float); q=q-q.mean(); return q/(np.linalg.norm(q)+1e-9)
Fz=np.array([feat(A[i]) for i in range(n)]); fl=Fz.reshape(n,-1); ff=Fz[:,:,::-1].reshape(n,-1)
S=ff@fl.T; D=fl@fl.T; np.fill_diagonal(S,0); np.fill_diagonal(D,0)
cop=((S>0.97)&(D<0.97))|(D>0.97)   # mirror or near-identical copy
par=list(range(n))
def find(x):
    while par[x]!=x: par[x]=par[par[x]]; x=par[x]
    return x
for a,b_ in zip(*np.where(np.triu(cop))): par[find(a)]=find(b_)
cg=np.array([find(i) for i in range(n)]); print("copy clusters",len(np.unique(cg)),"images in a cluster of size>1: %.1f%%"%((pd.Series(cg).map(pd.Series(cg).value_counts())>1).mean()*100))
out["C_copy_cluster_share"]=float((pd.Series(cg).map(pd.Series(cg).value_counts())>1).mean()*100)
def cv(split,seed):
    if split=="random": sp=KFold(5,shuffle=True,random_state=seed).split(F)
    else:
        gr=cg if split=="copy" else g
        ug,inv=np.unique(gr,return_inverse=True); perm=np.random.RandomState(seed).permutation(len(ug)); fold=(np.argsort(perm)%5)[inv]
        sp=[(np.where(fold!=k)[0],np.where(fold==k)[0]) for k in range(5)]
    P=np.zeros(n); leak=[]
    for tr,te in sp:
        m=make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(0,4,9))).fit(F[tr],np.log(y[tr])); P[te]=np.exp(m.predict(F[te]))
        trs=np.zeros(n,bool); trs[tr]=True; has=(cop[te][:,:]&trs[None,:]).any(1); leak.append(has.mean()); 
    return np.abs(P-y).mean(),ape(y,P).mean(),1-((P-y)**2).sum()/((y-y.mean())**2).sum(),np.mean(leak)
for split in ("random","copy","weight"):
    r=np.array([cv(split,s) for s in range(5)]); print("C",split,"MAE %.1f±%.1f MAPE %.1f±%.1f R2 %.3f  test-imgs with a copy in train: %.1f%%"%(r[:,0].mean(),r[:,0].std(ddof=1),r[:,1].mean(),r[:,1].std(ddof=1),r[:,2].mean(),r[:,3].mean()*100))
    out[f"C_{split}"]=r.mean(0).tolist()+r.std(0,ddof=1).tolist()
# ---------- D. turkey, cluster by bird ----------
lk=pd.read_csv(Tk+"linked.csv"); bird=lk.animal_id.values
ids={}; vals={}
for sp in ("random","birdday","bird"):
    Tt=[];Pp=[];Bb=[]
    for s in range(3):
        z=np.load(Tk+f"pred_{sp}_seed{s}.npz"); Tt+=list(z["y_true"]);Pp+=list(z["y_pred"]);Bb+=list(bird[z["idx"]])
    Tt,Pp,Bb=np.array(Tt,float),np.array(Pp,float),np.array(Bb); ids[sp]=(Tt,Pp,Bb); print("D",sp,"n",len(Tt),"MAPE %.1f MAE %.2f"%(ape(Tt,Pp).mean(),np.abs(Pp-Tt).mean()))
ub=np.unique(bird); idx={b:{sp:np.where(ids[sp][2]==b)[0] for sp in ids} for b in ub}
def stat(sample):
    r={}
    for sp in ids:
        ii=np.concatenate([idx[b][sp] for b in sample]); Tt,Pp,_=ids[sp]; r[sp]=(ape(Tt[ii],Pp[ii]).mean(),np.abs(Pp[ii]-Tt[ii]).mean())
    return r
bs=[stat(rng.choice(ub,len(ub))) for _ in range(B)]
for sp in ids:
    for j,nm in enumerate(("MAPE","MAE")):
        v=np.array([b[sp][j] for b in bs]); print("D CI",sp,nm,"%.2f–%.2f"%tuple(np.percentile(v,[2.5,97.5]))); out[f"D_{sp}_{nm}"]=np.percentile(v,[2.5,97.5]).tolist()
for a,b_ in (("bird","random"),("bird","birdday"),("birdday","random")):
    for j,nm in enumerate(("MAPE","MAE")):
        v=np.array([x[a][j]-x[b_][j] for x in bs]); print("D diff",a,"-",b_,nm,"%.2f–%.2f"%tuple(np.percentile(v,[2.5,97.5])),"P(<=0)=%.3f"%(v<=0).mean()); out[f"D_{a}-{b_}_{nm}"]=np.percentile(v,[2.5,97.5]).tolist()+[float((v<=0).mean())]
json.dump(out,open(W+"report/stats_boot_results.json","w"))
