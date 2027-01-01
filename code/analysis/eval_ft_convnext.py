import numpy as np, pandas as pd, json
import os; W=os.path.join(os.environ.get("CWB_WORKDIR","/home/user/work"),"")
def L(f): z=np.load(W+f); return z["y_true"].astype(float),z["y_pred"].astype(float),z["idx"]
T=[];R=[];C=[];S=[]
for s in range(3):
    t,p,i=L(f"pred_seed{s}.npz"); t2,c,i2=L(f"pred_convnext_seed{s}.npz"); assert (i==i2).all() and np.allclose(t,t2)
    T+=list(t);R+=list(p);C+=list(c)
    S.append((np.abs(c-t).mean(),(np.abs(c-t)/t).mean()*100,np.abs(p-t).mean(),(np.abs(p-t)/t).mean()*100))
S=np.array(S); T,R,C=map(np.array,(T,R,C))
print("per-seed convnext MAE/MAPE, resnet18 MAE/MAPE:\n",S.round(1)); print("mean",S.mean(0).round(1),"sd",S.std(0,ddof=1).round(1))
# frozen-feature predictions (same splits) for comparison
import os
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
df=pd.read_csv(W+"data_hf/labels.csv"); y=df.weight.values.astype(float); g=df.weight.values
keep=np.load(W+"scale_score.npy")<0.25; kidx=np.where(keep)[0]; gk=g[kidx]; ug=np.unique(gk)
FZ={}
for nm,f in (("DINOv2 frozen","feats_vit_small_patch14_dinov2.lvd142m.npy"),("ConvNeXt-T frozen","feats_convnext_tiny.fb_in22k_ft_in1k.npy")):
    F=np.load(W+f); P=[]
    for s in range(3):
        r=np.random.RandomState(s); te_g=set(r.choice(ug,int(len(ug)*0.2),replace=False)); te=np.array([v in te_g for v in gk]); tr=~te
        m=make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-1,5,13))).fit(F[kidx[tr]],np.log(y[kidx[tr]])); P+=list(np.exp(m.predict(F[kidx[te]])))
    FZ[nm]=np.array(P)
rng=np.random.RandomState(0); ugc,inv=np.unique(T,return_inverse=True); n=len(ugc); cnt=np.bincount(inv,minlength=n).astype(float)
def E(p,mae=False): return np.bincount(inv,weights=(np.abs(p-T) if mae else np.abs(p-T)/T*100),minlength=n)
draws=[rng.randint(0,n,n) for _ in range(5000)]
out={"seeds":S.tolist(),"pooled":{}, "diff":{}}
cands={"ResNet18":R,"ConvNeXt-T":C,**FZ}
for nm,p in cands.items(): out["pooled"][nm]=[float(E(p).sum()/cnt.sum()),float(E(p,True).sum()/cnt.sum())]
for a,b in (("ConvNeXt-T","ResNet18"),("ConvNeXt-T","DINOv2 frozen"),("ConvNeXt-T","ConvNeXt-T frozen")):
    for j,mae in enumerate((False,True)):
        ea,eb=E(cands[a],mae),E(cands[b],mae); d=np.array([(ea[s].sum()-eb[s].sum())/cnt[s].sum() for s in draws])
        pt=ea.sum()/cnt.sum()-eb.sum()/cnt.sum(); ci=np.percentile(d,[2.5,97.5]); out["diff"][f"{a}|{b}|{'MAE' if mae else 'MAPE'}"]=[float(pt),float(ci[0]),float(ci[1])]
        print(f"{a} − {b} {'MAE' if mae else 'MAPE'}: {pt:.2f} ({ci[0]:.2f}, {ci[1]:.2f})")
print(out["pooled"])
# per weight bin
for lo,hi in [(0,300),(300,600),(600,1200),(1200,3000)]:
    s=(T>=lo)&(T<hi); print(lo,hi,s.sum(),"ConvNeXt MAPE %.1f  ResNet18 %.1f"%((np.abs(C-T)/T)[s].mean()*100,(np.abs(R-T)/T)[s].mean()*100),"median rel err %.1f vs %.1f"%(np.median((C-T)/T)[s] if False else np.median(((C-T)/T)[s])*100,np.median(((R-T)/T)[s])*100))
out["within20"]={"ConvNeXt-T":float((np.abs(C-T)/T<0.2).mean()*100),"ResNet18":float((np.abs(R-T)/T<0.2).mean()*100)}; print(out["within20"])
json.dump(out,open(W+"report/ft_convnext_results.json","w"),ensure_ascii=False)
