import sys, os; sys.path.insert(0,os.path.join(os.environ.get("CWB_WORKDIR","/home/user/work"),"report"))
from style import *
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
d=pd.read_csv(os.path.join(os.environ.get('CWB_MFF','/home/user/mff/MFF-GBDT'),'GBDT/csvData/20210206-200-1198-manuals/20210206-1198_2D_3D_features.csv'))
d['bird']=d.imgName.str.extract(r'^(\d+)')[0].astype(int)
X=d.drop(columns=['weight','imgName','bird']).values; y=d.weight.values; g=d.bird.values; ub=np.unique(g)
def run(mk,mode,seed):
    if mode=='random': sp=KFold(5,shuffle=True,random_state=seed).split(X)
    else:
        perm=np.random.RandomState(seed).permutation(ub); fold=dict(zip(perm,np.arange(len(ub))%5)); f=np.array([fold[b] for b in g]); sp=[(np.where(f!=k)[0],np.where(f==k)[0]) for k in range(5)]
    P=np.zeros(len(y))
    for tr,te in sp: P[te]=np.exp(mk().fit(X[tr],np.log(y[tr])).predict(X[te]))
    return np.abs(P-y).mean(),(np.abs(P-y)/y).mean()*100
mods={'Gradient boosting (GBDT)':lambda:HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05,random_state=0),'Ridge':lambda:make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-2,3,12)))}
R={}
for n,mk in mods.items():
    for mode in ('random','bird'):
        R[(n,mode)]=np.array([run(mk,mode,s) for s in range(5)]); r=R[(n,mode)]
        print(n,mode,"MAE %.3f±%.3f MAPE %.1f±%.1f"%(r[:,0].mean(),r[:,0].std(ddof=1),r[:,1].mean(),r[:,1].std(ddof=1)))
fig,axs=plt.subplots(1,2,figsize=(8.4,3.7)); w=.35; cols={"random":OR,"bird":GN}; lab={"random":"Random 5-fold","bird":"Bird-group 5-fold"}
for ax,j,yl,fm in ((axs[0],1,"MAPE (%)","{:.1f}"),(axs[1],0,"MAE (kg)","{:.3f}")):
    for k,mode in enumerate(("random","bird")):
        for i,n in enumerate(mods):
            a=R[(n,mode)][:,j]; x=i+(k-.5)*w; ax.bar(x,a.mean(),w,color=cols[mode],alpha=.85,label=lab[mode] if i==0 else None)
            ax.scatter(x+np.linspace(-.05,.05,5),a,color="#182b45",s=8,zorder=3); ax.text(x,a.max()+(.15 if j==1 else .003),fm.format(a.mean()),ha="center",fontsize=10.5)
    ax.set_xticks(range(2),list(mods)); ax.set_ylabel(yl)
axs[0].axhline(15.1,color="#182b45",ls="--",lw=1); axs[0].text(1.45,15.25,"Predict median 15.1%",ha="right",fontsize=10.5); axs[0].set_ylim(0,19.5); axs[0].legend(frameon=False,fontsize=10.5,loc="upper left",ncol=2); axs[1].set_ylim(0,.22)
fig.tight_layout(); save_panels(fig,[[a] for a in axs],"figB1_broiler_feat")
