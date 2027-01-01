import sys, numpy as np, pandas as pd, torch, timm
from PIL import Image
root = sys.argv[1]; out = sys.argv[2]; name = sys.argv[3]
df = pd.read_csv(f"{root}/labels.csv"); print(df.head(3), len(df), flush=True)
m = timm.create_model(name, pretrained=True, num_classes=0).eval()
cfg = timm.data.resolve_data_config({}, model=m); tf = timm.data.create_transform(**cfg)
torch.set_num_threads(4)
fcol = [c for c in df.columns if 'file' in c.lower() or 'image' in c.lower() or 'name' in c.lower()][0]
feats = []
with torch.no_grad():
    for i in range(0, len(df), 32):
        x = torch.stack([tf(Image.open(f"{root}/images/{f}" if not str(f).startswith("images/") else f"{root}/{f}").convert("RGB")) for f in df[fcol][i:i+32]])
        feats.append(m(x).numpy())
        if i % 640 == 0: print(i, flush=True)
np.save(out, np.vstack(feats))
