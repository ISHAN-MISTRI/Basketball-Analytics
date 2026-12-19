from pathlib import Path
import cv2
import torch
import easyocr
import json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(2)
reader=easyocr.Reader(['en'],gpu=False,model_storage_directory=str(ROOT/'models/easyocr'),verbose=False)
cap=cv2.VideoCapture(str(ROOT/'data/sample_6270_300.mp4'))
records=[]
for t in [111.75,112,112.25,112.5,112.75]:
    cap.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,image=cap.read()
    crop=image[470:920,630:1250]
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,np.array([65,45,60]),np.array([115,255,255]))
    for name,variant in [('rgb',crop),('cyan',255-mask)]:
        result=reader.readtext(variant,allowlist='0123456789',detail=1,text_threshold=.4,low_text=.2)
        print(t,name,[(text,round(conf,3)) for _,text,conf in result],flush=True)
        cv2.imwrite(str(ROOT/'output'/f'front_{t}_{name}.jpg'),variant)
        records.append({'t':t,'variant':name,'readings':[{'text':text,'confidence':float(conf)} for _,text,conf in result]})
(ROOT/'output/front_ocr_results.json').write_text(json.dumps(records,indent=2))
