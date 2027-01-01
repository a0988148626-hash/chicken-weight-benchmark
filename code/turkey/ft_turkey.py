import sys, os, time, numpy as np, pandas as pd, torch, timm, torch.nn as nn
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
torch.set_num_threads(4)
name,EP,SEED,SPLIT=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
torch.manual_seed(SEED); np.random.seed(SEED)
import os; D=os.path.join(os.environ.get("CWB_TURKEY","/home/user/turkey"),""); df=pd.read_csv(D+"linked.csv"); y=df.BW.values.astype(np.float32)
cache=D+"imgs_turkey224.npy"
if not os.path.exists(cache):
    def ld(s):
        b,r=s.rsplit("_",1); im=Image.open(f"{D}annotated-data/Annotated_ID_RGB/{b}_rgb_{r}.png").convert("RGB")
        w,h=im.size; k=224/max(w,h); im=im.resize((max(1,round(w*k)),max(1,round(h*k))),Image.BILINEAR)
        c=Image.new("RGB",(224,224),(124,124,124)); c.paste(im,((224-im.size[0])//2,(224-im.size[1])//2)); return np.asarray(c)
    with ThreadPoolExecutor(4) as ex: np.save(cache,np.stack(list(ex.map(ld,df.crop_stem))))
A=np.load(cache)
rng=np.random.RandomState(SEED)
if SPLIT=="random": te=rng.rand(len(df))<0.2
else:
    key=df.animal_id if SPLIT=="bird" else df.animal_id+"_"+df.age.astype(str)
    u=np.unique(key); tg=set(rng.choice(u,int(round(len(u)*0.2)),replace=False)); te=np.array([k in tg for k in key])
tr=~te
print(SPLIT,"train",tr.sum(),"test",te.sum(),"test birds",df.animal_id[te].nunique(),"train birds",df.animal_id[tr].nunique(),"| birds in both",len(set(df.animal_id[tr])&set(df.animal_id[te])),flush=True)
mean=torch.tensor([0.485,0.456,0.406]).view(1,3,1,1)*255; std=torch.tensor([0.229,0.224,0.225]).view(1,3,1,1)*255
def prep(a,aug=False):
    x=torch.from_numpy(a).permute(0,3,1,2).float()
    if aug:
        if np.random.rand()<0.5: x=x.flip(3)
        x=x*(1+0.2*(torch.rand(x.shape[0],1,1,1)-0.5))+20*(torch.rand(x.shape[0],1,1,1)-0.5)
    return (x-mean)/std
m=timm.create_model(name,pretrained=True,num_classes=1); mu=np.log(y[tr]).mean()
opt=torch.optim.AdamW(m.parameters(),lr=5e-4,weight_decay=1e-4)
BS=32; idx=np.where(tr)[0]; steps=EP*(len(idx)//BS)
sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=5e-4,total_steps=steps,pct_start=0.15)
def evaluate():
    m.eval(); P=[]
    with torch.no_grad():
        for i in range(0,te.sum(),64): P.append(m(prep(A[te][i:i+64])).squeeze(1).numpy())
    p=np.exp(np.concatenate(P)+mu); t=y[te]; return np.abs(p-t).mean(),(np.abs(p-t)/t).mean()*100,p
for ep in range(EP):
    m.train(); np.random.shuffle(idx); t0=time.time(); L=0
    for i in range(0,len(idx)-BS+1,BS):
        b=idx[i:i+BS]; out=m(prep(A[b],True)).squeeze(1)
        loss=nn.functional.smooth_l1_loss(out,torch.from_numpy(np.log(y[b])-mu),beta=0.1)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); L+=loss.item()
    mae,mape,p=evaluate(); print(f"ep{ep+1}/{EP} loss {L/(len(idx)//BS):.4f} test MAE {mae:.2f} kg MAPE {mape:.1f}% ({time.time()-t0:.0f}s)",flush=True)
t=y[te]; np.savez(D+f"pred_{SPLIT}_seed{SEED}.npz",y_true=t,y_pred=p,idx=np.where(te)[0])
md=np.median(y[tr]); print("FINAL ft",f"{np.abs(p-t).mean():.2f}",f"{(np.abs(p-t)/t).mean()*100:.1f}")
print("FINAL median",f"{np.abs(t-md).mean():.2f}",f"{(np.abs(t-md)/t).mean()*100:.1f}")
