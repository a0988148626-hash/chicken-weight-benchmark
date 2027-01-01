import sys, glob, numpy as np
from sklearn.datasets import load_svmlight_file
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
d = sys.argv[1]
X, y, b = [], [], []
for k in range(1, 11):
    rows, lab = [], []
    for line in open(f"{d}/batch{k}.dat"):
        parts = line.split()
        lab.append(int(parts[0].split(";")[0]))
        v = np.zeros(128)
        for kv in parts[1:]:
            i, val = kv.split(":"); v[int(i)-1] = float(val)
        rows.append(v)
    X.append(np.array(rows)); y.append(np.array(lab)); b.append(np.full(len(lab), k))
X, y, b = np.vstack(X), np.concatenate(y), np.concatenate(b)
print("samples", X.shape, "classes", np.unique(y))
models = {
 "LogReg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
 "RF": lambda: RandomForestClassifier(300, n_jobs=-1, random_state=0)}
for n, mk in models.items():
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    print(f"[{n}] random split acc: {mk().fit(Xtr, ytr).score(Xte, yte):.3f}")
    a = [mk().fit(X[b==1], y[b==1]).score(X[b==k], y[b==k]) for k in range(2, 11)]
    print(f"[{n}] train batch1 -> batch2..10 mean acc: {np.mean(a):.3f}", np.round(a, 2))
    a = [mk().fit(X[b<k], y[b<k]).score(X[b==k], y[b==k]) for k in range(2, 11)]
    print(f"[{n}] rolling train 1..k-1 -> k mean acc: {np.mean(a):.3f}", np.round(a, 2))
