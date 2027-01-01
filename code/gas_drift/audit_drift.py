# Independent re-implementation (does not import gas_drift.py): checks the 18 LR and SVM cells of Table 2 and the weighted ensemble
import numpy as np, glob
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import os; D=os.path.join(os.environ.get("CWB_WORKDIR","/home/user/work"),"data_uci/")
rows=[]
for k in range(1,11):
    for l in open(D+f"batch{k}.dat"):
        t=l.split(); rows.append((k,int(t[0].split(";")[0]),[float(u.split(":")[1]) for u in t[1:]]))
B=np.array([r[0] for r in rows]); Y=np.array([r[1] for r in rows]); X=np.array([r[2] for r in rows])
def z(A,m,s): return (A-m)/s
def mean_acc(proto,model,method):
    accs=[]
    for k in range(2,11):
        tr=(B==1) if proto=="b1" else (B<k); te=B==k
        if method=="Raw standardization":
            m,s=X[tr].mean(0),X[tr].std(0); Xtr,Xte=z(X[tr],m,s),z(X[te],m,s)
        elif method=="Per-batch standardization":
            Xtr=np.vstack([ (X[B==j]-X[B==j].mean(0))/(X[B==j].std(0)+1e-8) for j in np.unique(B[tr])]); Xte=(X[te]-X[te].mean(0))/(X[te].std(0)+1e-8)
            ytr_order=np.concatenate([Y[B==j] for j in np.unique(B[tr])])
        else:
            m,s=X[tr].mean(0),X[tr].std(0); Xs,Xt=z(X[tr],m,s),z(X[te],m,s)
            Cs=np.cov(Xs.T)+np.eye(128); Ct=np.cov(Xt.T)+np.eye(128)
            def msq(C,p): w,V=np.linalg.eigh(C); return (V*w**p)@V.T
            Xtr=Xs@(msq(Cs,-0.5)@msq(Ct,0.5)); Xte=Xt
        ytr=Y[tr] if method!="Per-batch standardization" else ytr_order
        clf=LogisticRegression(max_iter=3000) if model=="LR" else SVC(C=10,gamma="scale")
        accs.append((clf.fit(Xtr,ytr).predict(Xte)==Y[te]).mean())
    return np.mean(accs)
out={}
for model in ("LR","SVM"):
    for method in ("Raw standardization","Per-batch standardization","CORAL"):
        for proto in ("b1","roll"):
            out[(model,method,proto)]=mean_acc(proto,model,method); print(model,method,proto,"%.3f"%out[(model,method,proto)],flush=True)
# weighted ensemble
accs=[]
for k in range(2,11):
    te=B==k; sc={j:(X[B==j].mean(0),X[B==j].std(0)) for j in range(1,k)}
    cl={j:SVC(C=10,gamma="scale").fit(z(X[B==j],*sc[j]),Y[B==j]) for j in range(1,k)}
    w={j:(1.0 if j==k-1 else (cl[j].predict(z(X[B==k-1],*sc[j]))==Y[B==k-1]).mean()) for j in cl}
    V=np.zeros((te.sum(),7))
    for j in cl:
        for i,p in enumerate(cl[j].predict(z(X[te],*sc[j]))): V[i,p]+=w[j]
    accs.append((V.argmax(1)==Y[te]).mean())
print("ensemble %.3f"%np.mean(accs)); out["ens"]=np.mean(accs)
import json; json.dump({"|".join(k) if isinstance(k,tuple) else k:v for k,v in out.items()},open("audit_drift_out.json","w"),ensure_ascii=False)
