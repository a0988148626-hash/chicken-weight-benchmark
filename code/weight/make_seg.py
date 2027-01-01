import numpy as np, pandas as pd, cv2, time
from PIL import Image, ImageOps
from ultralytics import YOLO
import os; W=os.path.join(os.environ.get("CWB_WORKDIR","/home/user/work"),""); S=224
m=YOLO("yolo11s-seg.pt"); ANIMALS=[14,15,16,17,18,19,20,21,22,23,77]
df=pd.read_csv(W+"data_hf/labels.csv"); N=len(df)
A_mask=np.zeros((N,S,S,3),np.uint8); A_box=np.zeros((N,S,S,3),np.uint8); F=np.zeros((N,8),np.float32)
t0=time.time()
for i0 in range(0,N,16):
    paths=[W+"data_hf/"+f for f in df.image[i0:i0+16]]
    rs=m.predict(paths,conf=0.05,imgsz=640,classes=ANIMALS,verbose=False,retina_masks=False)
    for j,r in enumerate(rs):
        i=i0+j; im=ImageOps.exif_transpose(Image.open(paths[j])).convert("RGB"); w,h=im.size
        if r.masks is None or len(r.boxes)==0 or (w,h)!=(r.orig_shape[1],r.orig_shape[0]):
            full=np.asarray(im.resize((S,S),Image.BILINEAR)); A_mask[i]=full; A_box[i]=full; continue
        k=int(r.boxes.conf.argmax()); poly=r.masks.xy[k]
        if len(poly)<3: full=np.asarray(im.resize((S,S),Image.BILINEAR)); A_mask[i]=full; A_box[i]=full; continue
        mk=np.zeros((h,w),np.uint8); cv2.fillPoly(mk,[poly.astype(np.int32)],1)
        ys,xs=np.where(mk>0)
        if len(xs)<50: full=np.asarray(im.resize((S,S),Image.BILINEAR)); A_mask[i]=full; A_box[i]=full; continue
        x1,x2,y1,y2=xs.min(),xs.max()+1,ys.min(),ys.max()+1; mw,mh=x2-x1,y2-y1; mg=0.10
        X1,Y1,X2,Y2=int(max(0,x1-mg*mw)),int(max(0,y1-mg*mh)),int(min(w,x2+mg*mw)),int(min(h,y2+mg*mh))
        arr=np.asarray(im); crop=arr[Y1:Y2,X1:X2]; mcrop=mk[Y1:Y2,X1:X2]
        A_box[i]=cv2.resize(crop,(S,S),interpolation=cv2.INTER_LINEAR)
        gray=np.full_like(crop,124); masked=np.where(mcrop[...,None]>0,crop,gray)
        A_mask[i]=cv2.resize(masked,(S,S),interpolation=cv2.INTER_LINEAR)
        area=mk.sum(); F[i]=[1,float(r.boxes.conf[k]),area/(w*h),mw/w,mh/h,area/(mw*mh),mw/mh,int(r.boxes.cls[k])]
    if i0%320==0: print(i0,f"{time.time()-t0:.0f}s",flush=True)
np.save(W+"seg/imgs_seg_masked224.npy",A_mask); np.save(W+"seg/imgs_seg_box224.npy",A_box); np.save(W+"seg/seg_feats.npy",F)
print("has mask",F[:,0].mean())
