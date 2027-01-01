import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image
plt.rcParams.update({"font.family":"Liberation Sans","axes.spines.top":False,"axes.spines.right":False,"font.size":9,"axes.titlesize":9.5,"axes.labelsize":9.5,"legend.fontsize":8,"xtick.labelsize":8.5,"ytick.labelsize":8.5,"axes.unicode_minus":False})
import os; W=os.path.join(os.environ.get("CWB_WORKDIR","/home/user/work"),""); R=W+"report/"
PB=["#2a9d8f","#3b6fd4","#f0a030","#c0508a"]; PBL=["0–300","300–600","600–1200",">1200"]; PBE=[0,300,600,1200,1e9]
BL,OR="#2563eb","#d97706"; DPI=300
def tag(ax,s): ax.text(-0.02,1.04,s,transform=ax.transAxes,fontsize=11,fontweight="bold",va="bottom",ha="right")
def binidx(t): return np.digitize(t,PBE[1:-1])

# ---------- Fig 1: dataset overview ----------
df=pd.read_csv(W+"data_hf/labels.csv"); y=df.weight.values.astype(float)
sz=[Image.open(W+"data_hf/"+f).size for f in df.image]; src=np.array(["640×640 px images" if s==(640,640) else "Smartphone originals" for s in sz])
sc=np.load(W+"scale_score.npy"); keep=sc<0.25
fig,axs=plt.subplots(1,3,figsize=(7.3,2.55))
bins=np.linspace(100,2100,41)
for s_,c in (("640×640 px images",BL),("Smartphone originals",OR)): axs[0].hist(y[src==s_],bins=bins,alpha=.7,color=c,label=s_)
axs[0].set_xlabel("Body weight (g)"); axs[0].set_ylabel("Images"); axs[0].legend(frameon=False,loc="center right",fontsize=7.5)
vc=pd.Series(y).value_counts(); axs[1].hist(vc.values,bins=25,color="#7c6fb0"); axs[1].axvline(vc.median(),color="#c0392b",ls="--",lw=1.2)
axs[1].text(vc.median()+4,axs[1].get_ylim()[1]*.88,f"median {vc.median():.0f}",color="#c0392b",fontsize=8)
axs[1].set_xlabel("Images per distinct weight value"); axs[1].set_ylabel("Weight values")
b=binidx(y); fr=[(~keep[b==k]).mean()*100 for k in range(4)]
bars=axs[2].bar(PBL,fr,color=PB)
for r_,v in zip(bars,fr): axs[2].text(r_.get_x()+r_.get_width()/2,v+1,f"{v:.0f}%",ha="center",fontsize=8)
axs[2].set_xticks(range(4),["0–\n300","300–\n600","600–\n1200",">1200"]); axs[2].set_xlabel("Weight bin (g)"); axs[2].set_ylabel("Excluded by scale filter (%)"); axs[2].set_ylim(0,78)
for a,s in zip(axs,"abc"): tag(a,s)
fig.tight_layout(w_pad=1.2); fig.savefig("fig1_dataset.png",dpi=DPI); plt.close()
print("fig1 excl by bin",np.round(fr,1),"n",len(y),"distinct",len(vc),"median img/weight",vc.median(),"kept",keep.sum())

# ---------- predictions ----------
def load(prefix):
    T,P=[],[]
    for s in range(3):
        z=np.load(f"{W}pred_{prefix}_seed{s}.npz") if prefix else np.load(f"{W}pred_seed{s}.npz"); T+=list(z["y_true"]); P+=list(z["y_pred"])
    return np.array(T),np.array(P)
T,P18=load(""); T2,PCN=load("convnext"); T3,PDN=load("dino")
assert np.allclose(T,T2) and np.allclose(T,T3)
for n,p in (("R18",P18),("CNX",PCN),("DINO",PDN)): print(n,"MAE %.1f MAPE %.1f"%(np.abs(p-T).mean(),(np.abs(p-T)/T).mean()*100),"within20 %.1f"%((np.abs(p-T)/T<=.2).mean()*100))
# Ridge (identical splits) — recomputed as in pred_figs.py
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
g=df.weight.values; F=np.load(W+"feats_resnet50.npy"); RR=[]
for s in range(3):
    z=np.load(f"{W}pred_seed{s}.npz"); kidx=np.where(keep)[0]; gk=g[kidx]; ug=np.unique(gk); rng=np.random.RandomState(s); te_g=set(rng.choice(ug,int(len(ug)*0.2),replace=False))
    te=np.array([v in te_g for v in gk]); tr=~te; assert np.array_equal(kidx[te],z["idx"])
    m=make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(0,4,9))).fit(F[kidx[tr]],np.log(y[kidx[tr]])); RR+=list(np.exp(m.predict(F[kidx[te]])))
PR=np.array(RR); print("Ridge MAE %.1f MAPE %.1f"%(np.abs(PR-T).mean(),(np.abs(PR-T)/T).mean()*100))

def agree(ax,t,p,lo,hi,log=False,nb=12,gridsize=32,legend=True,unit="g"):
    if log:
        ax.set_xscale("log"); ax.set_yscale("log"); ext=(np.log10(lo),np.log10(hi),np.log10(lo),np.log10(hi))
        ax.hexbin(t,p,gridsize=gridsize,xscale="log",yscale="log",bins="log",cmap="YlGnBu",mincnt=1,extent=ext,linewidths=.2)
    else: ax.hexbin(t,p,gridsize=gridsize,bins="log",cmap="YlGnBu",mincnt=1,extent=(lo,hi,lo,hi),linewidths=.2)
    xs=np.array([lo,hi]); ax.fill_between(xs,xs*.8,xs*1.2,color="#94a3b8",alpha=.22,zorder=0); ax.plot(xs,xs,color="#182b45",lw=.9,zorder=3)
    e=np.unique(np.quantile(t,np.linspace(0,1,nb+1))); idx=np.clip(np.digitize(t,e[1:-1]),0,len(e)-2)
    xm=np.array([np.median(t[idx==k]) for k in range(len(e)-1)]); q=np.array([np.percentile(p[idx==k],[25,50,75]) for k in range(len(e)-1)])
    ax.fill_between(xm,q[:,0],q[:,2],color="#f59e0b",alpha=.35,zorder=4,lw=0); ax.plot(xm,q[:,1],color="#d97706",lw=1.8,marker="o",ms=3,zorder=5)
    ax.set_xlim(lo,hi); ax.set_ylim(lo,hi)
    if legend: ax.legend(handles=[Patch(color="#2c7fb8",label="Sample density (darker = denser)"),Line2D([],[],color="#d97706",lw=1.8,marker="o",ms=3,label="Median prediction (binned)"),Patch(color="#f59e0b",alpha=.35,label="25–75% range"),Patch(color="#94a3b8",alpha=.3,label="±20% band"),Line2D([],[],color="#182b45",lw=.9,label="Ideal (predicted = true)")],frameon=False,fontsize=7,loc="upper left")
# ---------- Fig 2 ----------
fig,axs=plt.subplots(1,2,figsize=(7.2,3.5))
for ax,p,ttl,leg in ((axs[0],PR,"Frozen ResNet50 + Ridge",True),(axs[1],P18,"Fine-tuned ResNet18",False)):
    agree(ax,T,p,100,2300,log=True,legend=leg); ax.set_title(ttl); ax.set_xlabel("True body weight (g)"); ax.set_ylabel("Predicted body weight (g)")
    tk=[100,200,500,1000,2000]; ax.set_xticks(tk,[str(k) for k in tk]); ax.set_yticks(tk,[str(k) for k in tk])
for a,s in zip(axs,"ab"): tag(a,s)
fig.tight_layout(w_pad=1.5); fig.savefig("fig2_pred_vs_true.png",dpi=DPI); plt.close()

# ---------- Fig 3: bias by weight bin, three fine-tuned models ----------
fig,axs=plt.subplots(1,2,figsize=(7.2,3.0)); cols=["#8c96a8","#2a9d8f","#c0508a"]; names=["ResNet18","ConvNeXt-T","DINOv2 ViT-S/14"]; bi=binidx(T)
res={}
for k,(n,p) in enumerate(zip(names,(P18,PCN,PDN))):
    rel=(p-T)/T*100; med=[np.median(rel[bi==j]) for j in range(4)]; mape=[np.abs(rel[bi==j]).mean() for j in range(4)]; res[n]=(med,mape)
    x=np.arange(4)+(k-1)*.27
    axs[0].bar(x,med,.25,color=cols[k],label=n); axs[1].bar(x,mape,.25,color=cols[k],label=n)
nn=[int((bi==j).sum()) for j in range(4)]
for a in axs: a.set_xticks(range(4),[f"{l}\n(n={k})" for l,k in zip(PBL,nn)]); a.set_xlabel("True body-weight bin (g)")
axs[0].axhline(0,color="#182b45",lw=.8); axs[0].set_ylabel("Median relative error (%)"); axs[1].set_ylabel("MAPE (%)"); axs[0].legend(frameon=False,loc="lower left")
for a,s in zip(axs,"ab"): tag(a,s)
fig.tight_layout(w_pad=1.5); fig.savefig("fig3_bias_by_bin.png",dpi=DPI); plt.close()
print("bins n",nn); [print(n,np.round(v[0],1),np.round(v[1],1)) for n,v in res.items()]

# ---------- Fig 4: model comparison (per-seed MAPE) ----------
bb=json.load(open(R+"backbones_results.json"))["res"]; cn=json.load(open(R+"ft_convnext_results.json"))["seeds"]; dn=json.load(open(R+"ft_dino_results.json"))["seed"]
items=[("Predict training median",[37.5,52.1,61.5],"#cbd5e1")]
rn={"ResNet18 (a1_in1k)":"ResNet18","ResNet50 (a1_in1k)":"ResNet50","EfficientNet-B0 (ra_in1k)":"EfficientNet-B0","ConvNeXt-T (IN-22k→1k)":"ConvNeXt-T","CLIP ViT-B/32":"CLIP ViT-B/32","DINOv2 ViT-S/14":"DINOv2 ViT-S/14"}
print(list(bb.keys()))
for k,v in bb.items():
    nm=next((rn[a] for a in rn if k.startswith(a.split(" (")[0]) ),k); items.append((f"{nm} + Ridge (frozen)",v["MAPE"],"#7fa8d6"))
items.append(("ResNet18 (fine-tuned)",[m[1] for m in dn["ResNet18"]],"#e9a23b")); items.append(("ConvNeXt-T (fine-tuned)",[m[1] for m in dn["ConvNeXt-T"]],"#2a9d8f")); items.append(("DINOv2 ViT-S/14 (fine-tuned)",[m[1] for m in dn["DINOv2"]],"#c0508a"))
fig,ax=plt.subplots(figsize=(7.2,3.5)); yy=np.arange(len(items))[::-1]
for yv,(n,v,c) in zip(yy,items):
    v=list(np.round(v,1))
    ax.barh(yv,np.mean(v),color=c,height=.65); ax.scatter(v,[yv]*3,color="#182b45",s=10,zorder=3); ax.text(max(v)+1,yv,f"{np.mean(v):.1f}",va="center",fontsize=8)
ax.set_yticks(yy,[i[0] for i in items]); ax.set_xlabel("Test MAPE (%), mean of three weight-grouped splits (dots: individual splits)"); ax.set_xlim(0,70)
fig.tight_layout(); fig.savefig("fig4_model_comparison.png",dpi=DPI); plt.close()
print([(i[0],round(float(np.mean(i[1])),1)) for i in items])

# ---------- Fig 5: effect of evaluation protocol ----------
fig,axs=plt.subplots(1,3,figsize=(7.3,2.8))
lab=["Random\n5-fold","Copy\ngroups","Weight\ngroups"]; v=[21.3,22.1,24.2]
bs=axs[0].bar(lab,v,color=["#d97706","#8c96a8","#2563eb"]); [axs[0].text(r.get_x()+r.get_width()/2,x+.3,f"{x:.1f}",ha="center",fontsize=8) for r,x in zip(bs,v)]
axs[0].set_ylabel("MAPE (%)"); axs[0].set_ylim(0,29); axs[0].set_title("Chicken images\n(frozen ResNet50 + Ridge)",fontsize=8.5)
tk=[("Random",[14.6,13.8,14.6],"#d97706"),("Bird×day\ngroup",[14.0,14.4,14.3],"#8c96a8"),("Bird\ngroup",[16.6,15.9,16.0],"#2563eb")]
for i,(n,vv,c) in enumerate(tk): axs[1].bar(i,np.mean(vv),color=c); axs[1].scatter([i-.12,i,i+.12],vv,color="#182b45",s=9,zorder=3); axs[1].text(i,max(vv)+.9,f"{np.mean(vv):.1f}",ha="center",fontsize=8)
axs[1].set_xticks(range(3),[t[0] for t in tk]); axs[1].set_ylim(0,21); axs[1].set_title("Turkey images (fine-tuned\nResNet18, 3 seeds)",fontsize=8.5)
w=.36; gb=[9.3,11.7]; rg=[10.5,10.9]
axs[2].bar(np.arange(2)-w/2,gb,w,color="#2a9d8f",label="Gradient boosting"); axs[2].bar(np.arange(2)+w/2,rg,w,color="#c0508a",label="Ridge")
for i in range(2): axs[2].text(i-w/2,gb[i]+.25,f"{gb[i]:.1f}",ha="center",fontsize=8); axs[2].text(i+w/2,rg[i]+.25,f"{rg[i]:.1f}",ha="center",fontsize=8)
axs[2].set_xticks(range(2),["Random\n5-fold","Bird-group\n5-fold"]); axs[2].set_ylim(0,15.5); axs[2].legend(frameon=False,loc="upper left",fontsize=7.5); axs[2].set_title("Broiler depth-feature table\n(200 birds)",fontsize=8.5)
for a,s in zip(axs,"abc"): tag(a,s)
fig.tight_layout(w_pad=1.0); fig.savefig("fig5_protocols.png",dpi=DPI); plt.close()
print("done")
