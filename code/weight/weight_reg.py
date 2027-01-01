import sys, numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, KFold
df = pd.read_csv(sys.argv[1]); X = np.load(sys.argv[2]); y = df.weight.values.astype(float)
g = df.weight.values  # same weight value ~ same bird/session -> group to avoid leakage
def run(split, name):
    P = np.zeros(len(y))
    for tr, te in split:
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 9)))
        m.fit(X[tr], np.log(y[tr])); P[te] = np.exp(m.predict(X[te]))
    mae = np.abs(P-y).mean(); mape = (np.abs(P-y)/y).mean()*100
    print(f"{name}: MAE {mae:.1f} g, MAPE {mape:.1f}%, R2 {1-((P-y)**2).sum()/((y-y.mean())**2).sum():.3f}")
    for lo, hi in [(0,300),(300,600),(600,1200),(1200,3000)]:
        s=(y>=lo)&(y<hi); print(f"   {lo}-{hi} g n={s.sum()}: MAE {np.abs(P-y)[s].mean():.1f} g, MAPE {(np.abs(P-y)/y)[s].mean()*100:.1f}%")
run(KFold(5, shuffle=True, random_state=0).split(X), "random 5-fold (leaky)")
run(GroupKFold(5).split(X, y, g), "group 5-fold by weight value")
print("baseline predict-median MAE:", np.abs(y-np.median(y)).mean())
