"""Collect independent jersey views on the current tracks without trusting their identity."""
import json
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np
from PIL import Image,ImageDraw
from continuity_common import team_color
cv2.setNumThreads(2)
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/jersey_v5';OUT.mkdir(exist_ok=True)
data=json.loads((ROOT/'output/continuity_v2/player_tracks_final.json').read_text());frames=data['frames']
raw=[json.loads(x) for x in (ROOT/'output/detection_cache.jsonl').read_text().splitlines()]
locations=defaultdict(list)
for i,f in enumerate(frames):
    for p in f['players']:locations[p['track']].append((i,p))
chosen=defaultdict(list)
for track,items in locations.items():
    if len(items)<5:continue
    for fraction in np.linspace(.06,.94,6):
        i,p=items[round(fraction*(len(items)-1))]
        chosen[i].append(p)
cap=cv2.VideoCapture(str(ROOT/'data/sample_6270_300.mp4'));cap.set(cv2.CAP_PROP_POS_MSEC,75000);cursor=3750;views=[]
for i,f in enumerate(frames):
    if i not in chosen and i%6:continue
    target=round(f['t']*50)
    while cursor<target:cap.grab();cursor+=1
    ok,im=cap.read();cursor+=1
    if not ok:raise RuntimeError(f['t'])
    for p in chosen.get(i,[]):
        a,b,c,d=map(int,p['box']);h=d-b;w=c-a
        crop=im[max(0,b):min(1080,b+int(h*.72)),max(0,a):min(1920,c)]
        file=f'track_{p["track"]}_{f["t"]:.2f}.jpg';cv2.imwrite(str(OUT/file),crop)
        views.append({'track':p['track'],'t':f['t'],'file':file,'box':p['box'],'team_signal':team_color(im,p['box'])})
cap.release()
bytrack=defaultdict(list)
for v in views:bytrack[v['track']].append(v)
keys=sorted(bytrack)
for page,start in enumerate(range(0,len(keys),6)):
    sheet=Image.new('RGB',(1080,1260),'#14202a');draw=ImageDraw.Draw(sheet)
    for row,track in enumerate(keys[start:start+6]):
        for col,v in enumerate(sorted(bytrack[track],key=lambda v:v['t'])):
            card=Image.open(OUT/v['file']);card.thumbnail((175,175));x=col*180;y=row*210
            sheet.paste(card,(x+(175-card.width)//2,y+30));draw.text((x+4,y+8),f'T{track} {v["t"]:.2f}s {v["team_signal"] or "?"}',fill='white')
    sheet.save(OUT/f'tracks_page_{page}.jpg')
(OUT/'views.json').write_text(json.dumps(views));print(f'{len(views)} views, {len(bytrack)} tracks, {page+1} sheets')
