import numpy as np, torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
torch.set_num_threads(4)
A=np.load("imgs384x192.npy",mmap_mode="r")
m=CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval(); p=CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
texts=["a photo of a chicken standing or sitting on a digital weighing scale with a display",
       "a photo of a small digital kitchen scale on straw bedding",
       "a photo of a chicken on straw bedding",
       "a photo of a chicken in a wooden box",
       "a photo of a chicken on the floor"]
P=[]
with torch.no_grad():
    for i in range(0,len(A),64):
        ims=[Image.fromarray(np.asarray(a)) for a in A[i:i+64]]
        o=m(**p(text=texts,images=ims,return_tensors="pt",padding=True))
        P.append(o.logits_per_image.softmax(-1)[:,:2].sum(-1).numpy())
        if i%640==0: print(i,flush=True)
np.save("scale_score.npy",np.concatenate(P))
