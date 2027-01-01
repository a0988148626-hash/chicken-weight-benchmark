import pandas as pd, numpy as np, json
from ultralytics import YOLO
import os; m=YOLO(os.path.join(os.environ.get("CWB_YOLO_V2","/home/user/yolo_v2"),"weights/best.pt")); print(m.names)
df=pd.read_csv("data_hf/labels.csv"); out=[]
paths=[f"data_hf/{f}" for f in df.image]
for i in range(0,len(paths),64):
    for r in m.predict(paths[i:i+64],conf=0.10,imgsz=640,verbose=False,stream=False):
        h,w=r.orig_shape
        if len(r.boxes)==0: out.append(None); continue
        k=int(r.boxes.conf.argmax()); b=r.boxes.xyxy[k].tolist()
        out.append([*b,float(r.boxes.conf[k]),int(r.boxes.cls[k]),w,h,len(r.boxes)])
    if i%640==0: print(i,flush=True)
json.dump(out,open("yolo_boxes_v2.json","w"))
