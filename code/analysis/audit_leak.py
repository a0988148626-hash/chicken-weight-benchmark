import numpy as np, pandas as pd
from PIL import Image
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold
import os; W=os.path.join(os.environ.get("CWB_WORKDIR","/home/user/work"),"")
df=pd.read_csv(W+"data_hf/labels.csv"); y=df.weight.values.astype(float); g=df.weight.values; n=len(y)
F=np.load(W+"feats_resnet50.npy"); A=np.load(W+"imgs224.npy",mmap_mode="r")
def feat(a):
    q=np.asarray(Image.fromarray(np.asarray(a)).convert("L").resize((16,16),Image.BILINEAR),float); q-=q.mean(); return q/(np.linalg.norm(q)+1e-9)
Z=np.array([feat(A[i]) for i in range(n)]); fl=Z.reshape(n,-1); ff=Z[:,:,::-1].reshape(n,-1)
S=ff@fl.T; Dm=fl@fl.T; np.fill_diagonal(S,0); np.fill_diagonal(Dm,0)
mirror=(S>0.97)&(Dm<0.97); near=Dm>0.97
anycopy=(mirror|near)
print("images with mirror copy %.1f%%"%(mirror.any(1).mean()*100), " with mirror copy of SAME weight %.1f%%"%(((mirror&(g[:,None]==g[None,:])).any(1)).mean()*100),"cross-weight mirror pairs",int(((mirror&(g[:,None]!=g[None,:])).sum())//2))
# union-find
par=list(range(n))
def f(x):
    while par[x]!=x: par[x]=par[par[x]]; x=par[x]
    return x
for a,b in zip(*np.where(np.triu(anycopy))): par[f(a)]=f(b)
cg=np.array([f(i) for i in range(n)]); sz=pd.Series(cg).map(pd.Series(cg).value_counts()); print("share in cluster>1: %.1f%%  clusters %d"%((sz>1).mean()*100,len(np.unique(cg))))
def run(split,seed):
    if split=="random": sp=list(KFold(5,shuffle=True,random_state=seed).split(F))
    else:
        gr=cg if split=="copy" else g; u,inv=np.unique(gr,return_inverse=True); fold=(np.argsort(np.random.RandomState(seed).permutation(len(u)))%5)[inv]; sp=[(np.where(fold!=k)[0],np.where(fold==k)[0]) for k in range(5)]
    P=np.zeros(n); lk=[]
    for tr,te in sp:
        m=make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(0,4,9))).fit(F[tr],np.log(y[tr])); P[te]=np.exp(m.predict(F[te]))
        trm=np.zeros(n,bool); trm[tr]=True; lk.append((anycopy[te]&trm[None,:]).any(1).mean())
    return np.abs(P-y).mean(),(np.abs(P-y)/y).mean()*100,1-((P-y)**2).sum()/((y-y.mean())**2).sum(),np.mean(lk)*100
for sp in ("random","copy","weight"):
    r=np.array([run(sp,s) for s in range(100,105)]); print(sp,"MAE %.1f±%.1f MAPE %.1f±%.1f R2 %.3f leak %.1f%%"%(r[:,0].mean(),r[:,0].std(ddof=1),r[:,1].mean(),r[:,1].std(ddof=1),r[:,2].mean(),r[:,3].mean()))
