import numpy as np, json
import os; W=os.path.join(os.environ.get("CWB_WORKDIR","/home/user/work"),"")
def L(f): z=np.load(W+f); return z["y_true"].astype(float),z["y_pred"].astype(float),z["idx"]
files={"No augmentation":"pred_augnone_seed{}.npz","Flip + brightness/contrast (original setting)":"pred_seed{}.npz","Strong augmentation":"pred_augstrong_seed{}.npz"}
T=None;P={};S={}
for nm,f in files.items():
    pp=[];ss=[];tt=[]
    for s in range(3):
        t,p,i=L(f.format(s)); pp+=list(p);tt+=list(t);ss.append(((np.abs(p-t)).mean(),(np.abs(p-t)/t).mean()*100))
        if nm=="No augmentation": ref=i
    P[nm]=np.array(pp);S[nm]=np.array(ss)
    if T is None: T=np.array(tt)
    else: assert np.allclose(T,np.array(tt))
rng=np.random.RandomState(0); ug,inv=np.unique(T,return_inverse=True); n=len(ug); cnt=np.bincount(inv,minlength=n).astype(float)
def E(p,mae): return np.bincount(inv,weights=(np.abs(p-T) if mae else np.abs(p-T)/T*100),minlength=n)
draws=[rng.randint(0,n,n) for _ in range(5000)]; out={"seed":{k:v.tolist() for k,v in S.items()},"diff":{}}
for k,v in S.items(): print(k,"MAE %.1f±%.1f MAPE %.1f±%.1f"%(v[:,0].mean(),v[:,0].std(ddof=1),v[:,1].mean(),v[:,1].std(ddof=1)),v[:,1].round(1))
for a,b in (("Strong augmentation","No augmentation"),("Strong augmentation","Flip + brightness/contrast (original setting)"),("Flip + brightness/contrast (original setting)","No augmentation")):
    for mae in (False,True):
        ea,eb=E(P[a],mae),E(P[b],mae); d=np.array([(ea[s].sum()-eb[s].sum())/cnt[s].sum() for s in draws]); pt=(ea.sum()-eb.sum())/cnt.sum(); ci=np.percentile(d,[2.5,97.5])
        out["diff"][f"{a}|{b}|{'MAE' if mae else 'MAPE'}"]=[float(pt),float(ci[0]),float(ci[1])]; print(a,"−",b,"MAE" if mae else "MAPE","%.2f (%.2f, %.2f)"%(pt,*ci))
json.dump(out,open(W+"report/aug_results.json","w"),ensure_ascii=False)
