import numpy as np, json, sys, time
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score
from scipy.linalg import sqrtm, inv
import os; D=os.path.join(os.environ.get("CWB_WORKDIR","/home/user/work"),"data_uci/")
X=[];y=[];b=[]
for k in range(1,11):
    for l in open(D+f"batch{k}.dat"):
        p=l.split(); y.append(int(p[0].split(";")[0])); X.append([float(t.split(":")[1]) for t in p[1:]]); b.append(k)
X=np.array(X);y=np.array(y);b=np.array(b)
def bnorm(Xb):  # per-batch z-score (uses the batch's own, label-free statistics)
    return (Xb-Xb.mean(0))/(Xb.std(0)+1e-8)
Xb=np.vstack([bnorm(X[b==k]) for k in range(1,11)]); yb=np.concatenate([y[b==k] for k in range(1,11)])  # batches are contiguous
assert np.array_equal(yb,y)
def coral(Xs,Xt,lam=1.0):
    Cs=np.cov(Xs,rowvar=False)+lam*np.eye(Xs.shape[1]); Ct=np.cov(Xt,rowvar=False)+lam*np.eye(Xs.shape[1])
    A=np.real(inv(sqrtm(Cs)))@np.real(sqrtm(Ct)); return Xs@A
def mk(name,seed):
    if name=="LR": return LogisticRegression(max_iter=3000)
    if name=="SVM": return SVC(C=10,gamma="scale")
    if name=="RF": return RandomForestClassifier(300,random_state=seed,n_jobs=4)
    if name=="MLP": return MLPClassifier((128,64),max_iter=400,random_state=seed,early_stopping=False,alpha=1e-3)
res={}
def rec(key,k,pred,ytrue):
    res.setdefault(key,{}).setdefault(k,[]).append((float((pred==ytrue).mean()),float(balanced_accuracy_score(ytrue,pred))))
def train_idx(proto,k): return (b==1) if proto=="b1" else (b<k)
t0=time.time()
for proto in ("b1","roll"):
    for k in range(2,11):
        tr=train_idx(proto,k); te=b==k
        for m in ("LR","SVM","RF","MLP"):
            seeds=(0,1,2) if m in ("RF","MLP") else (0,)
            for s in seeds:
                # 1) raw: global standardization fitted on training data
                sc=StandardScaler().fit(X[tr]); mdl=mk(m,s).fit(sc.transform(X[tr]),y[tr]); rec((proto,m,"Raw standardization"),k,mdl.predict(sc.transform(X[te])),y[te])
                # 2) per-batch normalisation (train batches each normalised by own stats; test batch by its own, label-free)
                mdl=mk(m,s).fit(Xb[tr],y[tr]); rec((proto,m,"Per-batch standardization"),k,mdl.predict(Xb[te]),y[te])
                # 3) CORAL on globally standardised data: align train covariance to test batch covariance (unlabelled)
                Xs=sc.transform(X[tr]); Xt=sc.transform(X[te]); Xa=coral(Xs,Xt); mdl=mk(m,s).fit(Xa,y[tr]); rec((proto,m,"CORAL"),k,mdl.predict(Xt),y[te])
        print(proto,k,round(time.time()-t0),"s",flush=True)
# Vergara-style weighted ensemble of per-batch SVMs (rolling only)
sc=StandardScaler().fit(X[b==1])
for k in range(2,11):
    te=b==k; Xt=X[te]
    clfs={j:SVC(C=10,gamma="scale").fit(StandardScaler().fit(X[b==j]).transform(X[b==j]),y[b==j]) for j in range(1,k)}
    scs={j:StandardScaler().fit(X[b==j]) for j in range(1,k)}
    P={j:clfs[j].predict(scs[j].transform(Xt)) for j in clfs}
    w={}
    for j in clfs:
        if j==k-1: w[j]=1.0
        else: w[j]=float((clfs[j].predict(scs[j].transform(X[b==k-1]))==y[b==k-1]).mean())
    votes=np.zeros((te.sum(),7))
    for j in clfs:
        for i,pj in enumerate(P[j]): votes[i,pj]+=w[j]
    rec(("roll","SVM ensemble","Weighted ensemble"),k,votes.argmax(1),y[te])
out={"|".join(k):{str(kk):np.mean(v,0).tolist() for kk,v in d.items()} for k,d in res.items()}
json.dump(out,open(os.path.join(os.environ.get("CWB_WORKDIR","/home/user/work"),"report/gas_drift_results.json"),"w"),ensure_ascii=False)
print("\n%-6s %-8s %-10s  acc(mean 2-10)  balAcc  | per-batch acc"%("proto","model","method"))
for key in sorted(res):
    pb=[np.mean([a for a,_ in res[key][k]]) for k in range(2,11)]; bb=[np.mean([a for _,a in res[key][k]]) for k in range(2,11)]
    print("%-6s %-8s %-10s  %.3f   %.3f | %s"%(*key,np.mean(pb),np.mean(bb)," ".join("%.2f"%v for v in pb)))
