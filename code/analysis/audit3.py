import numpy as np, pandas as pd, re
from docx import Document
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import os; W=os.path.join(os.environ.get("CWB_WORKDIR","/home/user/work"),"")
d=Document("家禽公開資料集機器學習基準實驗報告.docx")
T={}
for t in d.tables:
    r=[[c.text.strip() for c in row.cells] for row in t.rows]
    h=r[0]
    if h[0]=="模型" and h[1]=="MAE (g)": T[9]=r
    if h[0].startswith("比較"): T[6]=r
    if h[0]=="骨幹": T[8]=r
def sg(x,dd=1):
    r=round(x,dd); return ("+" if r>0 else "−" if r<0 else "")+f"{abs(r):.{dd}f}"
def cb(E,cnt,n,B=20000,seed=777):
    rng=np.random.RandomState(seed); out={}
    S=rng.randint(0,n,(B,n))
    for k,(a,b) in E.items():
        da=(np.take(a,S).sum(1)-np.take(b,S).sum(1))/np.take(cnt,S).sum(1); out[k]=(a.sum()/cnt.sum()-b.sum()/cnt.sum(),*np.percentile(da,[2.5,97.5]))
    return out
def L(f): z=np.load(W+f); return z["y_true"].astype(float),z["y_pred"].astype(float),z["idx"]
# pooled arrays
Tt=np.concatenate([L(f"pred_seed{s}.npz")[0] for s in range(3)])
P={"FT":np.concatenate([L(f"pred_seed{s}.npz")[1] for s in range(3)]),"SegBox":np.concatenate([L(f"pred_segbox_seed{s}.npz")[1] for s in range(3)]),"SegMask":np.concatenate([L(f"pred_segmask_seed{s}.npz")[1] for s in range(3)])}
# ridge ResNet50 predictions on same splits
df=pd.read_csv(W+"data_hf/labels.csv"); y=df.weight.values.astype(float); g=df.weight.values; keep=np.load(W+"scale_score.npy")<0.25; kidx=np.where(keep)[0]; gk=g[kidx]; ug=np.unique(gk)
def ridge(f,alphas):
    F=np.load(W+f); out=[]
    for s in range(3):
        r=np.random.RandomState(s); te_g=set(r.choice(ug,int(len(ug)*0.2),replace=False)); te=np.array([v in te_g for v in gk]); tr=~te
        m=make_pipeline(StandardScaler(),RidgeCV(alphas=alphas)).fit(F[kidx[tr]],np.log(y[kidx[tr]])); out+=list(np.exp(m.predict(F[kidx[te]])))
    return np.array(out)
P["Ridge"]=ridge("feats_resnet50.npy",np.logspace(0,4,9))
ug2,inv=np.unique(Tt,return_inverse=True); n=len(ug2); cnt=np.bincount(inv,minlength=n).astype(float)
def E(p,mae=False): return np.bincount(inv,weights=(np.abs(p-Tt) if mae else np.abs(p-Tt)/Tt*100),minlength=n)
print("Table 6 (A part) recompute vs doc")
rows=T[6][1:]
pairs=[("FT","Ridge"),("SegBox","FT"),("SegMask","FT"),("SegMask","SegBox")]
for r,(a,b) in zip(rows[:4],pairs):
    m=cb({"m":(E(P[a]),E(P[b])),"e":(E(P[a],True),E(P[b],True))},cnt,n)
    exp=[sg(m["m"][0]),f"{sg(m['m'][1])} 至 {sg(m['m'][2])}",sg(m["e"][0]),f"{sg(m['e'][1])} 至 {sg(m['e'][2])}"]
    print(r[0],"| doc:",r[1:],"| recomputed:",exp, "OK" if exp==r[1:] else "DIFF")
# all-data
T2=np.concatenate([L(f"pred_allfull_seed{s}.npz")[0] for s in range(3)]); A1=np.concatenate([L(f"pred_allfull_seed{s}.npz")[1] for s in range(3)]); A2=np.concatenate([L(f"pred_allmask_seed{s}.npz")[1] for s in range(3)])
u2,inv2=np.unique(T2,return_inverse=True); n2=len(u2); c2=np.bincount(inv2,minlength=n2).astype(float)
Ea=lambda p,mae=False: np.bincount(inv2,weights=(np.abs(p-T2) if mae else np.abs(p-T2)/T2*100),minlength=n2)
m=cb({"m":(Ea(A2),Ea(A1)),"e":(Ea(A2,True),Ea(A1,True))},c2,n2); r=rows[4]
exp=[sg(m["m"][0]),f"{sg(m['m'][1])} 至 {sg(m['m'][2])}",sg(m["e"][0]),f"{sg(m['e'][1])} 至 {sg(m['e'][2])}"]; print(r[0],"| doc:",r[1:],"| recomputed:",exp,"OK" if exp==r[1:] else "DIFF")
print("n clusters",n,n2,"rows",len(Tt),len(T2))
# Table 8 frozen backbones
print("Table 8")
names={"ResNet18":"feats_resnet18.a1_in1k.npy","ResNet50":"feats_resnet50.npy","EfficientNet-B0":"feats_efficientnet_b0.ra_in1k.npy","ConvNeXt-T":"feats_convnext_tiny.fb_in22k_ft_in1k.npy","CLIP ViT-B/32":"feats_vit_base_patch32_clip_224.openai.npy","DINOv2 ViT-S/14":"feats_vit_small_patch14_dinov2.lvd142m.npy"}
preds={k:ridge(f,np.logspace(-1,5,13)) for k,f in names.items()}
Tk=[];
for s in range(3):
    r_=np.random.RandomState(s); te_g=set(r_.choice(ug,int(len(ug)*0.2),replace=False)); te=np.array([v in te_g for v in gk]); Tk+=list(y[kidx[te]])
Tk=np.array(Tk); assert np.allclose(Tk,Tt)
for r in T[8][1:]:
    k=r[0]; p=preds[k]; per=[]
    # per-seed
    o=0
    for s in range(3):
        r_=np.random.RandomState(s); te_g=set(r_.choice(ug,int(len(ug)*0.2),replace=False)); te=np.array([v in te_g for v in gk]); m_=te.sum(); tt=y[kidx[te]]; pp=p[o:o+m_]; o+=m_; per.append((np.abs(pp-tt).mean(),(np.abs(pp-tt)/tt).mean()*100))
    per=np.array(per); f=lambda a:"%.1f±%.1f"%(a.mean(),a.std(ddof=1))
    base=cb({"b":(E(p),E(preds["ResNet50"])),"f":(E(p),E(P["FT"]))},cnt,n)
    d1="—" if k=="ResNet50" else f"{sg(base['b'][0])}（{sg(base['b'][1])} 至 {sg(base['b'][2])}）"; d2=f"{sg(base['f'][0])}（{sg(base['f'][1])} 至 {sg(base['f'][2])}）"
    ok=(r[2]==f(per[:,0]) and r[3]==f(per[:,1]) and r[4]==d1 and r[5]==d2)
    print(k,"OK" if ok else "DIFF",r[2:],"|",f(per[:,0]),f(per[:,1]),d1,d2)
# Table 9
print("Table 9")
Cc=np.concatenate([L(f"pred_convnext_seed{s}.npz")[1] for s in range(3)]); Dd=np.concatenate([L(f"pred_dino_seed{s}.npz")[1] for s in range(3)])
for r in T[9][1:]:
    nm=r[0]; 
    if nm=="微調 ResNet18": continue
    p={"微調 ConvNeXt-T":Cc,"微調 DINOv2 ViT-S/14":Dd,"凍結 DINOv2 ViT-S/14＋Ridge":preds["DINOv2 ViT-S/14"],"凍結 ConvNeXt-T＋Ridge":preds["ConvNeXt-T"]}[nm]
    m=cb({"m":(E(p),E(P["FT"]))},cnt,n)["m"]; e=f"{sg(m[0])}（{sg(m[1])} 至 {sg(m[2])}）"; print(nm,"OK" if e==r[4] else "DIFF","doc",r[4],"recomputed",e)
# claims in text
for nm,p in (("ResNet18",P["FT"]),("ConvNeXt",Cc),("DINOv2",Dd)): print("within20",nm,"%.1f"%((np.abs(p-Tt)/Tt<0.2).mean()*100))
