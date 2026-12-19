import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
cv2.setNumThreads(2)
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/jersey_v5'
frames=json.loads((ROOT/'output/continuity_v2/player_tracks_final.json').read_text())['frames'];targets={0,1,7,10,12,16,20,24,2004,2005,2007,2009}
cap=cv2.VideoCapture(str(ROOT/'data/sample_6270_300.mp4'));cap.set(cv2.CAP_PROP_POS_MSEC,75000);cursor=3750;cards={k:[] for k in targets}
for i,f in enumerate(frames):
    if i%12 and not(f['scene']==2 and i%6==0):continue
    target=round(f['t']*50)
    while cursor<target:cap.grab();cursor+=1
    ok,im=cap.read();cursor+=1
    if not ok:raise RuntimeError(f['t'])
    for p in f['players']:
        if p['track'] not in targets:continue
        a,b,c,d=map(int,p['box']);h=d-b;w=c-a
        crop=im[max(0,b+int(h*.13)):min(1080,b+int(h*.58)),max(0,a+int(w*.1)):min(1920,c-int(w*.1))]
        if not crop.size:continue
        hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV);mask=255-cv2.inRange(hsv,np.array([65,18,85]),np.array([115,255,255]))
        filename=f'dense_T{p["track"]}_{f["t"]:.2f}.jpg';cv2.imwrite(str(OUT/filename),crop)
        card=Image.new('RGB',(240,190),'#15212a')
        for col,img in enumerate([Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)),Image.fromarray(mask).convert('RGB')]):
            scale=min(115/img.width,160/img.height);img=img.resize((round(img.width*scale),round(img.height*scale)));card.paste(img,(col*120,25))
        ImageDraw.Draw(card).text((4,4),f'T{p["track"]} {f["t"]:.2f}s',fill='white');cards[p['track']].append(card)
cap.release()
for track,images in cards.items():
    sheet=Image.new('RGB',(1440,max(190,((len(images)+5)//6)*190)),'#15212a')
    for j,img in enumerate(images):sheet.paste(img,((j%6)*240,(j//6)*190))
    sheet.save(OUT/f'white_dense_T{track}.jpg')
print({k:len(v) for k,v in cards.items()})
