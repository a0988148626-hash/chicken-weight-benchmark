import numpy as np, re, glob
from docx import Document
import os; W=os.path.join(os.environ.get("CWB_WORKDIR","/home/user/work"),"")
d=Document("家禽公開資料集機器學習基準實驗報告.docx")
def tbl(i): return [[c.text.strip() for c in r.cells] for r in d.tables[i].rows]
def find(prefix):
    for t in d.tables:
        r=[[c.text.strip() for c in row.cells] for row in t.rows]
        if r[0][0].startswith(prefix): return r
for i,t in enumerate(d.tables): print(i,len(t.rows),t.rows[0].cells[0].text.strip()[:12])
# ---- per-seed numbers from raw npz ----
def seedstats(f):
    out=[]
    for s in range(3):
        z=np.load(W+f.format(s)); t=z["y_true"].astype(float); p=z["y_pred"].astype(float); out.append((np.abs(p-t).mean(),(np.abs(p-t)/t).mean()*100))
    return np.array(out)
def fmt(a):
    a=np.round(a,1); return "%.1f±%.1f"%(round(float(a.mean()),1),a.std(ddof=1))
res={"ResNet18":"pred_seed{}.npz","ConvNeXt":"pred_convnext_seed{}.npz","DINOv2":"pred_dino_seed{}.npz","無增強":"pred_augnone_seed{}.npz","強增強":"pred_augstrong_seed{}.npz"}
S={k:seedstats(v) for k,v in res.items()}
for k,v in S.items(): print(k,"MAE",fmt(v[:,0]),"MAPE",fmt(v[:,1]),"seedMAPE",v[:,1].round(1))
# compare with logs FINAL
import subprocess
for k,pat in (("ConvNeXt","ft_convnext_{}.log"),("DINOv2","ft_dino_{}.log"),("無增強","ft_augnone_{}.log"),("強增強","ft_augstrong_{}.log"),("ResNet18","ft_seed{}.log")):
    L=[]
    for s in range(3):
        for l in open(W+pat.format(s)):
            if l.startswith("FINAL ft"): L.append([float(x) for x in l.split()[2:4]])
    L=np.array(L); print("log vs npz",k,np.abs(L-S[k]).max().round(2))
# ---- docx tables 9 and 10 ----
t9=[r for r in [[c.text.strip() for c in row.cells] for tt in d.tables for row in tt.rows[:1]] ][:0] or next([[c.text.strip() for c in row.cells] for row in tt.rows] for tt in d.tables if tt.rows[0].cells[0].text.strip()=="模型" and tt.rows[0].cells[1].text.strip()=="MAE (g)"); t10=find("訓練增強")
print("T9");[print(" ",r) for r in t9]; print("T10");[print(" ",r) for r in t10]
exp9={"微調 ResNet18":S["ResNet18"],"微調 ConvNeXt-T":S["ConvNeXt"],"微調 DINOv2 ViT-S/14":S["DINOv2"]}
for r in t9[1:]:
    if r[0] in exp9: a=exp9[r[0]]; assert r[1]==fmt(a[:,0]) and r[2]==fmt(a[:,1]) and r[3]=="、".join("%.1f"%x for x in a[:,1]),("T9 mismatch",r)
print("T9 fine-tune rows OK")
S["原設定"]=S["ResNet18"]
for r in t10[1:]:
    key={"無增強":"無增強","翻轉＋亮度對比（原設定）":"原設定","強增強":"強增強"}[r[0]]; a=S[key]; assert r[1]==fmt(a[:,0]) and r[2]==fmt(a[:,1]) and r[3]=="、".join("%.1f"%x for x in a[:,1]),("T10 mismatch",r)
print("T10 rows OK")
