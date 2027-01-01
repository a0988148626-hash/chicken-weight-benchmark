import numpy as np, json
import os; W=os.path.join(os.environ.get("CWB_WORKDIR","/home/user/work"),"")
def L(f): z=np.load(W+f); return z["y_true"].astype(float),z["y_pred"].astype(float),z["idx"]
names={"ResNet18":"pred_seed{}.npz","ConvNeXt-T":"pred_convnext_seed{}.npz","DINOv2":"pred_dino_seed{}.npz"}
P={};S={};T=None
for nm,f in names.items():
    pp=[];ss=[];tt=[]
    for s in range(3):
        t,p,i=L(f.format(s)); pp+=list(p);tt+=list(t);ss.append(((np.abs(p-t)).mean(),(np.abs(p-t)/t).mean()*100))
    P[nm]=np.array(pp);S[nm]=np.array(ss)
    if T is None: T=np.array(tt)
    else: assert np.allclose(T,np.array(tt))
for k,v in S.items(): print(k,"MAE %.1f±%.1f MAPE %.1f±%.1f"%(v[:,0].mean(),v[:,0].std(ddof=1),v[:,1].mean(),v[:,1].std(ddof=1)),v[:,1].round(1))
rng=np.random.RandomState(0); ug,inv=np.unique(T,return_inverse=True); n=len(ug); cnt=np.bincount(inv,minlength=n).astype(float)
def E(p,mae): return np.bincount(inv,weights=(np.abs(p-T) if mae else np.abs(p-T)/T*100),minlength=n)
draws=[rng.randint(0,n,n) for _ in range(5000)]; out={"seed":{k:v.tolist() for k,v in S.items()},"diff":{},"within20":{},"bins":{}}
for a,b in (("DINOv2","ResNet18"),("DINOv2","ConvNeXt-T")):
    for mae in (False,True):
        ea,eb=E(P[a],mae),E(P[b],mae); d=np.array([(ea[s].sum()-eb[s].sum())/cnt[s].sum() for s in draws]); pt=(ea.sum()-eb.sum())/cnt.sum(); ci=np.percentile(d,[2.5,97.5])
        out["diff"][f"{a}|{b}|{'MAE' if mae else 'MAPE'}"]=[float(pt),float(ci[0]),float(ci[1])]; print(a,"−",b,"MAE" if mae else "MAPE","%.2f (%.2f, %.2f)"%(pt,*ci))
for k,p in P.items():
    out["within20"][k]=float((np.abs(p-T)/T<0.2).mean()*100)
    out["bins"][k]=[[float((np.abs(p-T)/T)[(T>=lo)&(T<hi)].mean()*100),float(np.median(((p-T)/T)[(T>=lo)&(T<hi)])*100)] for lo,hi in [(0,300),(300,600),(600,1200),(1200,3000)]]
print(out["within20"]); print({k:np.round(v,1).tolist() for k,v in out["bins"].items()})
json.dump(out,open(W+"report/ft_dino_results.json","w"),ensure_ascii=False)
