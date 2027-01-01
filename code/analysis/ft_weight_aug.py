import sys, os, time, numpy as np, pandas as pd, torch, timm, torch.nn as nn
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
torch.set_num_threads(4); SEED=int(sys.argv[3]); torch.manual_seed(SEED); np.random.seed(SEED)
root="data_hf"; W,H=384,192; name=sys.argv[1]; EP=int(sys.argv[2]); AUG=sys.argv[4]
df=pd.read_csv(f"{root}/labels.csv"); y=df.weight.values.astype(np.float32); g=df.weight.values
cache=f"imgs{W}x{H}.npy"
if not os.path.exists(cache):
    ld=lambda f: np.asarray(Image.open(f"{root}/{f}").convert("RGB").resize((W,H),Image.BILINEAR))
    with ThreadPoolExecutor(4) as ex: A=np.stack(list(ex.map(ld,df.image)))
    np.save(cache,A)
A=np.load(cache)
keep=np.load("scale_score.npy")<0.25
kept_idx=np.where(keep)[0]
print("kept",keep.sum(),"of",len(keep),flush=True)
A=A[keep]; df=df[keep].reset_index(drop=True); y=y[keep]; g=g[keep]
# fixed group holdout: 20% of weight values
ug=np.unique(g); rng=np.random.RandomState(SEED); te_g=set(rng.choice(ug,int(len(ug)*0.2),replace=False))
te=np.array([v in te_g for v in g]); tr=~te
print("train",tr.sum(),"test",te.sum(),flush=True)
mean=torch.tensor([0.485,0.456,0.406]).view(1,3,1,1)*255; std=torch.tensor([0.229,0.224,0.225]).view(1,3,1,1)*255
import torchvision.transforms.v2 as T
strong=T.Compose([T.RandomResizedCrop((H,W),scale=(0.6,1.0),ratio=(1.7,2.3),antialias=True),T.RandomRotation(8),T.ColorJitter(0.3,0.3,0.3,0.03)])
def prep(a,aug=False):
    x=torch.from_numpy(a).permute(0,3,1,2).float()
    if aug and AUG=="base":
        if np.random.rand()<0.5: x=x.flip(3)
        x=x*(1+0.2*(torch.rand(x.shape[0],1,1,1)-0.5))+20*(torch.rand(x.shape[0],1,1,1)-0.5)
    elif aug and AUG=="strong":
        x=torch.stack([strong((xi/255.).clamp(0,1))*255 for xi in x])
        if np.random.rand()<0.5: x=x.flip(3)
    return (x-mean)/std
m=timm.create_model(name,pretrained=True,num_classes=1)
mu=np.log(y[tr]).mean()
opt=torch.optim.AdamW(m.parameters(),lr=1e-3 if False else 5e-4,weight_decay=1e-4)
BS=32; idx=np.where(tr)[0]; steps=EP*(len(idx)//BS)
sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=5e-4,total_steps=steps,pct_start=0.15)
def evaluate():
    m.eval(); P=[]
    with torch.no_grad():
        for i in range(0,te.sum(),64):
            P.append(m(prep(A[te][i:i+64])).squeeze(1).numpy())
    p=np.exp(np.concatenate(P)+mu); t=y[te]
    return np.abs(p-t).mean(), (np.abs(p-t)/t).mean()*100, p
for ep in range(EP):
    m.train(); np.random.shuffle(idx); t0=time.time(); L=0
    for i in range(0,len(idx)-BS+1,BS):
        b=idx[i:i+BS]; out=m(prep(A[b],True)).squeeze(1)
        loss=nn.functional.smooth_l1_loss(out,torch.from_numpy(np.log(y[b])-mu),beta=0.1)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); L+=loss.item()
    mae,mape,p=evaluate()
    print(f"ep{ep+1}/{EP} loss {L/(len(idx)//BS):.4f} test MAE {mae:.1f} g MAPE {mape:.1f}% ({time.time()-t0:.0f}s)",flush=True)
t=y[te]
np.savez(f"pred_aug{AUG}_seed{SEED}.npz",y_true=t,y_pred=p,idx=kept_idx[te])
for lo,hi in [(0,300),(300,600),(600,1200),(1200,3000)]:
    s=(t>=lo)&(t<hi)
    if s.sum(): print(f"  {lo}-{hi} g n={s.sum()}: MAE {np.abs(p-t)[s].mean():.1f} MAPE {(np.abs(p-t)/t)[s].mean()*100:.1f}%")
print("FINAL ft",f"{np.abs(p-t).mean():.1f}",f"{(np.abs(p-t)/t).mean()*100:.1f}");print("predict-median MAE:",np.abs(y[te]-np.median(y[tr])).mean())
