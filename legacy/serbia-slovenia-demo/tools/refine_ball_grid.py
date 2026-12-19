"""Recover balls missed by full-frame resizing, without relying on the prior path."""
import json
import os
from pathlib import Path
import cv2
import torch
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/continuity_v2'
os.environ['USE_TF']='0';os.environ['USE_TORCH']='1';os.environ['HF_HOME']=str(ROOT/'models/huggingface')
cv2.setNumThreads(2)
from detector_backend import BasketballDetector
model=BasketballDetector(ROOT.parent/'basketball-ai-v2/basketball_analytics/checkpoint_best_ema.pth',confidence_threshold=.3,device='cuda' if torch.cuda.is_available() else 'cpu')
raw=[json.loads(line) for line in (ROOT/'output/detection_cache.jsonl').read_text().splitlines()]
cap=cv2.VideoCapture(str(ROOT/'data/sample_6270_300.mp4'));cap.set(cv2.CAP_PROP_POS_MSEC,75000);cursor=3750;result={};count=0
for index,frame in enumerate(raw):
    if index%6 or frame['t']>111.4:continue
    target=round(frame['t']*50)
    while cursor<target:cap.grab();cursor+=1
    ok,image=cap.read();cursor+=1
    if not ok:raise RuntimeError(frame['t'])
    balls=[]
    for x in [0,640,1280]:
        y=280;detections=model.predict_all_entities(image[y:y+640,x:x+640])['ball'];count+=1
        for box,conf,kind in zip(detections.xyxy,detections.confidence,detections.class_id):
            a,b,c,d=map(float,box)
            if kind==0 and 10<c-a<65 and 10<d-b<65:balls.append({'box':[a+x,b+y,c+x,d+y],'confidence':float(conf),'class_id':0,'source':'independent_court_crop'})
    result[str(frame['t'])]=balls
    if count%30==0:print(f'Ball recovery: {count} court crops',flush=True)
cap.release();(OUT/'ball_grid.json').write_text(json.dumps(result));print(f'Recovered {sum(len(v) for v in result.values())} candidate balls in {count} crops',flush=True)
