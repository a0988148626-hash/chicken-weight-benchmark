import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import os; W=os.path.join(os.environ.get("CWB_WORKDIR","/home/user/work"),"")
df=pd.read_csv(W+"data_hf/labels.csv"); y=df.weight.values.astype(float); g=df.weight.values
keep=np.load(W+"scale_score.npy")<0.25; F=np.load(W+"seg/seg_feats.npy"); kidx=np.where(keep)[0]
X=F[:,[0,2,3,4,5,6]].copy(); X[:,1]=np.sqrt(X[:,1])  # has_mask, sqrt(area frac), bw, bh, fill, aspect
R=[]
for s in range(3):
    gk=g[kidx]; ug=np.unique(gk); rng=np.random.RandomState(s); te_g=set(rng.choice(ug,int(len(ug)*0.2),replace=False))
    te=np.array([v in te_g for v in gk]); tr=~te; a,b=kidx[tr],kidx[te]
    m=HistGradientBoostingRegressor(max_iter=200,learning_rate=0.05,random_state=0).fit(X[a],np.log(y[a])); p=np.exp(m.predict(X[b])); t=y[b]
    R.append((np.abs(p-t).mean(),(np.abs(p-t)/t).mean()*100)); print(s,"geom-only MAE %.1f MAPE %.1f"%R[-1])
a=np.array(R); print("mean MAE %.1f±%.1f MAPE %.1f±%.1f"%(a[:,0].mean(),a[:,0].std(ddof=1),a[:,1].mean(),a[:,1].std(ddof=1)))
