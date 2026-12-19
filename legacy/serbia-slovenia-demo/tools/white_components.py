"""Read cyan number components directly when text localization misses tiny digits."""
from pathlib import Path
from collections import Counter,defaultdict
import json
import cv2
import numpy as np
import torch
import easyocr
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/continuity_v2'
cv2.setNumThreads(2);torch.set_num_threads(2)
reader=easyocr.Reader(['en'],gpu=False,model_storage_directory=str(ROOT/'models/easyocr'),verbose=False)
results=[];cards=[]
for file in sorted(OUT.glob('white_track_*.jpg')):
    image=cv2.imread(str(file));h,w=image.shape[:2];hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,np.array([65,15,70]),np.array([115,255,255]))
    mask[:,:int(w*.2)]=0;mask[:,int(w*.8):]=0
    n,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
    parts=[]
    for x,y,cw,ch,area in stats[1:]:
        if ch>=7 and cw>=3 and area>=9 and .15<cw/ch<1.4 and .22*w<x+cw/2<.78*w and .25*h<y+ch/2<.82*h:parts.append([x,y,x+cw,y+ch])
    proposals=list(parts)
    for i,a in enumerate(parts):
        for b in parts[i+1:]:
            if min(a[3],b[3])-max(a[1],b[1])<.5*min(a[3]-a[1],b[3]-b[1]):continue
            union=[min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])]
            if (union[2]-union[0])/(union[3]-union[1])<2.2:proposals.append(union)
    proposals=sorted(proposals,key=lambda b:(b[3]-b[1])*(b[2]-b[0]),reverse=True)[:3]
    readings=[]
    for a,b,c,d in proposals:
        roi=255-mask[max(0,b-2):d+2,max(0,a-2):c+2]
        roi=cv2.resize(roi,None,fx=max(2,64/roi.shape[0]),fy=max(2,64/roi.shape[0]),interpolation=cv2.INTER_CUBIC)
        found=reader.recognize(roi,allowlist='0123456789',detail=1)
        valid=[(str(t),float(conf)) for _,t,conf in found if str(t) in ['0','1','4','5','6','7','13','14','15','22'] and conf>.7]
        readings.extend({'number':t,'confidence':conf,'box':[int(a),int(b),int(c),int(d)]} for t,conf in valid)
        if valid:
            card=Image.fromarray(roi);card.thumbnail((140,90));cards.append((card,file.stem.replace('white_track_','')+' '+','.join(t for t,_ in valid)))
    track=int(file.stem.split('_')[2]);time_s=float(file.stem.split('_')[3])
    results.append({'track':track,'time_s':time_s,'evidence_file':file.name,'readings':readings})
votes=defaultdict(Counter)
for item in results:
    for number in {r['number'] for r in item['readings']}:votes[item['track']][number]+=1
(OUT/'white_component_ocr.json').write_text(json.dumps({'evidence':results,'votes':{k:dict(v) for k,v in votes.items()}},indent=2))
sheet=Image.new('RGB',(1280,max(120,((len(cards)+7)//8)*120)),'#13202a');draw=ImageDraw.Draw(sheet)
for i,(card,label) in enumerate(cards):
    x,y=(i%8)*160,(i//8)*120;sheet.paste(card,(x,y+25));draw.text((x+2,y+3),label,fill='white')
sheet.save(OUT/'white_component_audit.jpg')
print({k:dict(v) for k,v in votes.items()},flush=True)
