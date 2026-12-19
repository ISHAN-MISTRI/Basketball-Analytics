"""Colour-isolated complete glyph proposals; keep per-view evidence and abstain."""
import os,json,csv,re
from pathlib import Path
from collections import Counter,defaultdict
os.environ['USE_TF']='0';os.environ['USE_TORCH']='1'
import cv2
import numpy as np
import torch
import easyocr
cv2.setNumThreads(2);torch.set_num_threads(2)
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/jersey_v5'
views=json.loads((OUT/'views.json').read_text());roster={(p['team'],p['jersey']):p['name'] for p in csv.DictReader((ROOT/'data/official_players.csv').open())}
reader=easyocr.Reader(['en'],gpu=torch.cuda.is_available(),model_storage_directory=str(ROOT/'models/easyocr'),download_enabled=False,verbose=False)
results=[]
for i,v in enumerate(views):
    im=cv2.imread(str(OUT/v['file']));ch,cw=im.shape[:2];full_h=(v['box'][3]-v['box'][1]);hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    # White jerseys use cyan ink; black jerseys use white ink. Both must contain a full glyph.
    signals={'SLO':cv2.inRange(hsv,np.array([65,20,85]),np.array([115,255,255])), 'SRB':cv2.inRange(hsv,np.array([0,0,175]),np.array([179,85,255]))}
    candidates=[]
    for team,mask in signals.items():
        mask[:int(full_h*.17)]=0;mask[min(ch,int(full_h*.53)):]=0;mask[:,:int(cw*.18)]=0;mask[:,int(cw*.82):]=0
        _,_,stats,_=cv2.connectedComponentsWithStats(mask)
        parts=[]
        for x,y,w,h,area in stats[1:]:
            if max(7,.035*full_h)<=h<=.20*full_h and w>=2 and area>=8 and .10<w/h<1.5:parts.append([x,y,x+w,y+h])
        proposals=list(parts)
        for a in parts:
            for b in parts:
                if b[0]<=a[0]:continue
                ha=a[3]-a[1];hb=b[3]-b[1]
                if .65<ha/hb<1.55 and abs((a[1]+a[3]-b[1]-b[3])/2)<.28*max(ha,hb) and 0<=b[0]-a[2]<.6*max(ha,hb):
                    proposals.append([a[0],min(a[1],b[1]),b[2],max(a[3],b[3])])
        proposals=sorted(proposals,key=lambda b:(b[3]-b[1])*(b[2]-b[0]),reverse=True)[:3]
        for n,(a,b,c,d) in enumerate(proposals):
            if not(.22<cw and (c-a)/(d-b)<2.2):continue
            a=max(0,a-2);b=max(0,b-2);c=min(cw,c+2);d=min(ch,d+2)
            ink=255-mask[b:d,a:c];crop=im[b:d,a:c];scale=max(2,64/ink.shape[0])
            ink=cv2.resize(ink,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
            gray=cv2.resize(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
            readings=[]
            for variant in [cv2.copyMakeBorder(ink,8,8,8,8,cv2.BORDER_CONSTANT,value=255),gray]:
                for _,number,conf in reader.recognize(variant,allowlist='0123456789',detail=1):
                    number=str(number).strip()
                    if re.fullmatch(r'\d{1,2}',number) and (team,number) in roster and conf>.65:
                        if len(number)==2 and (c-a)/(d-b)<.58:continue
                        readings.append({'number':number,'confidence':float(conf),'team':team})
            if readings:
                name=f'number_{Path(v["file"]).stem}_{team}_{n}.jpg';cv2.imwrite(str(OUT/name),crop)
                candidates.append({'readings':readings,'file':name,'box':list(map(int,[a,b,c,d]))})
    results.append({**v,'candidates':candidates})
    if i%30==0:print(f'Jersey OCR {i}/{len(views)}',flush=True)
votes=defaultdict(Counter)
for v in results:
    unique={(r['team'],r['number']) for c in v['candidates'] for r in c['readings']}
    for team,number in unique:votes[v['track']][team+':'+number]+=1
(OUT/'ocr_proposals.json').write_text(json.dumps({'views':results,'votes':{k:dict(v) for k,v in votes.items()},'automatic_proposals_only':True,'acceptance':'Proposals require visual review of full glyph, temporal ownership and no simultaneous identity conflicts.'},indent=2))
print(json.dumps({k:dict(v) for k,v in votes.items()}))
