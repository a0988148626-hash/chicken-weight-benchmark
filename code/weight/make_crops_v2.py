import json, numpy as np, pandas as pd
from PIL import Image, ImageOps
from concurrent.futures import ThreadPoolExecutor
df=pd.read_csv("data_hf/labels.csv"); B=json.load(open("yolo_boxes_v2.json")); S=224; BAD=[]
def f(i):
    im=ImageOps.exif_transpose(Image.open(f"data_hf/{df.image[i]}")).convert("RGB"); b=B[i]
    if b is not None and (im.width,im.height)!=(b[6],b[7]): b=None; BAD.append(i)
    if b is not None:
        x1,y1,x2,y2=b[:4]; w,h=x2-x1,y2-y1; m=0.15
        box=(max(0,x1-m*w),max(0,y1-m*h),min(im.width,x2+m*w),min(im.height,y2+m*h))
        if box[2]>box[0] and box[3]>box[1]: im=im.crop(box)
    return np.asarray(im.resize((S,S),Image.BILINEAR))
with ThreadPoolExecutor(4) as ex: A=np.stack(list(ex.map(f,range(len(df)))))
print("size mismatch",len(BAD)); np.save("imgs_crop224_v2.npy",A)
