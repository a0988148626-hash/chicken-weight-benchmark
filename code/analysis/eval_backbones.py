import numpy as np, pandas as pd, json, glob, os, time
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import os; W=os.path.join(os.environ.get("CWB_WORKDIR","/home/user/work"),"")
df=pd.read_csv(W+"data_hf/labels.csv"); y=df.weight.values.astype(float); g=df.weight.values
keep=np.load(W+"scale_score.npy")<0.25; kidx=np.where(keep)[0]; gk=g[kidx]; ug=np.unique(gk)
feats={"ResNet50 (a1_in1k)":W+"feats_resnet50.npy"}
names={"resnet18.a1_in1k":"ResNet18 (a1_in1k)","efficientnet_b0.ra_in1k":"EfficientNet-B0 (ra_in1k)","convnext_tiny.fb_in22k_ft_in1k":"ConvNeXt-T (IN-22k→1k)","vit_small_patch14_dinov2.lvd142m":"DINOv2 ViT-S/14","vit_base_patch32_clip_224.openai":"CLIP ViT-B/32"}
for k,v in names.items():
    f=W+f"feats_{k}.npy"
    if os.path.exists(f): feats[v]=f
splits=[]
for s in range(3):
    r=np.random.RandomState(s); te_g=set(r.choice(ug,int(len(ug)*0.2),replace=False)); te=np.array([v in te_g for v in gk]); splits.append((kidx[~te],kidx[te]))
res={}; preds={}
for nm,f in feats.items():
    F=np.load(f); t0=time.time(); M=[];P=[];A=[];pp=[]
    for tr,te in splits:
        m=make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-1,5,13))).fit(F[tr],np.log(y[tr])); p=np.exp(m.predict(F[te])); t=y[te]
        M.append(np.abs(p-t).mean()); P.append((np.abs(p-t)/t).mean()*100); A.append(float(m[-1].alpha_)); pp.append(p)
    res[nm]=dict(dim=int(F.shape[1]),MAE=M,MAPE=P,alpha=A); preds[nm]=np.concatenate(pp)
    print("%-28s dim %4d  MAE %.1f±%.1f  MAPE %.1f±%.1f  alpha %s  (%.0fs)"%(nm,F.shape[1],np.mean(M),np.std(M,ddof=1),np.mean(P),np.std(P,ddof=1),A,time.time()-t0),flush=True)
# pooled cluster bootstrap vs ResNet50 and vs fine-tuned ResNet18
T=np.concatenate([y[te] for _,te in splits]); G=T.copy()
FT=np.concatenate([np.load(W+f"pred_seed{s}.npz")["y_pred"].astype(float) for s in range(3)])
rng=np.random.RandomState(0); ugc,inv=np.unique(G,return_inverse=True); n=len(ugc); cnt=np.bincount(inv,minlength=n).astype(float)
E={nm:np.bincount(inv,weights=np.abs(p-T)/T*100,minlength=n) for nm,p in preds.items()}; E["Fine-tuned ResNet18"]=np.bincount(inv,weights=np.abs(FT-T)/T*100,minlength=n)
base="ResNet50 (a1_in1k)"; draws=[rng.randint(0,n,n) for _ in range(5000)]
out={"res":res,"diff_vs_resnet50":{},"diff_vs_ft":{},"pooled_mape":{}}
for nm in E:
    out["pooled_mape"][nm]=float(E[nm].sum()/cnt.sum())
    if nm!=base:
        d=np.array([(E[nm][s].sum()-E[base][s].sum())/cnt[s].sum() for s in draws]); out["diff_vs_resnet50"][nm]=[float(E[nm].sum()/cnt.sum()-E[base].sum()/cnt.sum()),*np.percentile(d,[2.5,97.5]).tolist()]
        print("pooled MAPE diff %s − ResNet50: %.2f (%.2f, %.2f)"%(nm,*out["diff_vs_resnet50"][nm]))
for nm in E:
    if nm!="Fine-tuned ResNet18":
        d=np.array([(E[nm][s].sum()-E["Fine-tuned ResNet18"][s].sum())/cnt[s].sum() for s in draws]); out["diff_vs_ft"][nm]=[float(E[nm].sum()/cnt.sum()-E["Fine-tuned ResNet18"].sum()/cnt.sum()),*np.percentile(d,[2.5,97.5]).tolist()]
        print("pooled MAPE diff %s − Fine-tuned ResNet18: %.2f (%.2f, %.2f)"%(nm,*out["diff_vs_ft"][nm]))
print({k:round(v,2) for k,v in out["pooled_mape"].items()})
json.dump(out,open(W+"report/backbones_results.json","w"),ensure_ascii=False)
