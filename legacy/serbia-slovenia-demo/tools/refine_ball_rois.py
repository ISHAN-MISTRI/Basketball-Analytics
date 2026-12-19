"""Re-detect the small ball at native crop scale around supported track regions."""
import json
import os
from pathlib import Path
import cv2
import torch
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/continuity_v2'
os.environ['USE_TF']='0';os.environ['USE_TORCH']='1';os.environ['HF_HOME']=str(ROOT/'models/huggingface')
cv2.setNumThreads(2)
from detector_backend import BasketballDetector
raw=[json.loads(line) for line in (ROOT/'output/detection_cache.jsonl').read_text().splitlines()]
path=json.loads((OUT/'ball_path.json').read_text())['frames']
model=BasketballDetector(ROOT.parent/'basketball-ai-v2/basketball_analytics/checkpoint_best_ema.pth',confidence_threshold=.30,device='cuda' if torch.cuda.is_available() else 'cpu')
cap=cv2.VideoCapture(str(ROOT/'data/sample_6270_300.mp4'));cap.set(cv2.CAP_PROP_POS_MSEC,75000);cursor=3750
results={};previous=None;previous_t=-100;processed=0
for index,(source,state) in enumerate(zip(raw,path)):
    if state['point'] is not None:previous=state['point'];previous_t=source['t']
    if index%3 or source['t']>111.45:continue
    point=state['point'] if state['point'] is not None else (previous if source['t']-previous_t<.6 else None)
    if point is None:continue
    target=round(source['t']*50)
    while cursor<target:cap.grab();cursor+=1
    ok,image=cap.read();cursor+=1
    if not ok:raise RuntimeError(source['t'])
    cx,cy=map(int,point);x=max(0,min(1408,cx-256));y=max(0,min(568,cy-256))
    crop=image[y:y+512,x:x+512]
    detections=model.predict_all_entities(crop)['ball']
    balls=[]
    for box,confidence,kind in zip(detections.xyxy,detections.confidence,detections.class_id):
        if kind!=0:continue
        a,b,c,d=map(float,box)
        if not 10<c-a<65 or not 10<d-b<65:continue
        balls.append({'box':[a+x,b+y,c+x,d+y],'confidence':float(confidence),'class_id':0,'source':'native_scale_ROI'})
    results[str(source['t'])]=balls;processed+=1
    if processed%24==0:print(f'Refined {processed} ball crops',flush=True)
cap.release()
(OUT/'ball_roi.json').write_text(json.dumps(results))
print(f'Added {sum(len(v) for v in results.values())} ROI ball detections from {processed} crops',flush=True)
