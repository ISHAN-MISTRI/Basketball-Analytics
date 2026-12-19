"""Recognize light cyan jersey digits in wide shots, retaining all evidence."""
import json
from pathlib import Path
from collections import defaultdict,Counter
import cv2
cv2.setNumThreads(2)
import numpy as np
import torch
import easyocr
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/continuity_v2';OUT.mkdir(exist_ok=True)
torch.set_num_threads(2)
data=json.loads((ROOT/'output/tracks_fixed.json').read_text())
old=json.loads((ROOT/'output/identity_proposals.json').read_text())
white={t['track'] for t in old['tracks'] if t['team']=='SLO'}
capture=cv2.VideoCapture(str(ROOT/'data/sample_6270_300.mp4'))
views=defaultdict(list)
for index,frame in enumerate(data['frames']):
    if index%6 or frame['scene_mode']=='closeup':continue
    capture.set(cv2.CAP_PROP_POS_MSEC,frame['t']*1000);ok,image=capture.read()
    if not ok:continue
    for p in frame['players']:
        if p['track'] not in white:continue
        x1,y1,x2,y2=map(int,p['box']);w=x2-x1;h=y2-y1
        crop=image[max(0,y1+int(h*.17)):min(1080,y1+int(h*.66)),max(0,x1+int(w*.14)):min(1920,x1+int(w*.86))]
        if not crop.size:continue
        hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
        white_fraction=np.mean((hsv[:,:,1]<75)&(hsv[:,:,2]>140))
        if white_fraction<.45:continue
        # Avoid hidden torsos and sideways slivers: prioritize large, sharp views.
        quality=float(cv2.Laplacian(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),cv2.CV_64F).var())*w*h
        views[p['track']].append({'t':frame['t'],'crop':crop,'quality':quality})
capture.release()
reader=easyocr.Reader(['en'],gpu=False,model_storage_directory=str(ROOT/'models/easyocr'),verbose=False)
cards=[];results=[]
for track,crops in views.items():
    chosen=[]
    for view in sorted(crops,key=lambda c:c['quality'],reverse=True):
        if all(abs(view['t']-other['t'])>.6 for other in chosen):chosen.append(view)
        if len(chosen)==3:break
    readings=[]
    for view in chosen:
        crop=view['crop'];hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
        mask=cv2.inRange(hsv,np.array([65,35,65]),np.array([115,255,255]))
        # White border removes the long side stripe from the text detector.
        mask[:,:int(mask.shape[1]*.15)]=0;mask[:,int(mask.shape[1]*.85):]=0
        up=cv2.resize(255-mask,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)
        found=reader.readtext(up,allowlist='0123456789',detail=1,text_threshold=.35,low_text=.15,canvas_size=640)
        valid=[]
        for box,text,confidence in found:
            if str(text) not in ['0','1','4','5','6','7','13','14','15','22'] or confidence<.6:continue
            points=np.array(box);bw,bh=points.max(0)-points.min(0)
            if bh<18 or bw/bh>2.3:continue
            valid.append({'number':str(text),'confidence':float(confidence)})
        rawfile=f'white_track_{track}_{view["t"]:.2f}.jpg'
        cv2.imwrite(str(OUT/rawfile),crop)
        readings.append({'time_s':view['t'],'file':rawfile,'readings':valid})
        card=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB));card.thumbnail((150,170));cards.append((card,f'T{track} {view["t"]:.1f}s '+','.join(r['number'] for r in valid)))
    votes=Counter(r['number'] for v in readings for r in v['readings'])
    results.append({'track':track,'readings':readings,'votes':dict(votes)})
    print(track,dict(votes),flush=True)
rows=(len(cards)+7)//8
sheet=Image.new('RGB',(1280,max(200,rows*200)),'#14202a');draw=ImageDraw.Draw(sheet)
for i,(card,label) in enumerate(cards):
    x,y=(i%8)*160,(i//8)*200;sheet.paste(card,(x,y+25));draw.text((x+2,y+5),label,fill='white')
sheet.save(OUT/'white_jersey_audit.jpg')
(OUT/'white_ocr.json').write_text(json.dumps(results,indent=2))
