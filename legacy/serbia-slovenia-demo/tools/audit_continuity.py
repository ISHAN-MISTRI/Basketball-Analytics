import json
from pathlib import Path
import cv2
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/continuity_v2'
cv2.setNumThreads(2)
ball=json.loads((OUT/'ball_path.json').read_text())['frames']
players=json.loads((OUT/'player_tracks_final.json').read_text())['frames']
cap=cv2.VideoCapture(str(ROOT/'data/sample_6270_300.mp4'))
cards=[]
for seconds in range(75,112):
    f=min(ball,key=lambda f:abs(f['t']-seconds))
    cap.set(cv2.CAP_PROP_POS_MSEC,seconds*1000);ok,image=cap.read()
    if not ok:continue
    if f['point'] is not None:
        x,y=map(int,f['point']);cv2.circle(image,(x,y),17,(0,220,255),2)
        a=max(0,x-90);b=max(0,y-90);crop=image[b:min(1080,y+90),a:min(1920,x+90)]
    else:crop=cv2.resize(image,(180,101))
    card=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB));card.thumbnail((180,180));cards.append((card,f'{seconds}s {f["status"]}'))
sheet=Image.new('RGB',(1800,840),'#10202a');draw=ImageDraw.Draw(sheet)
for i,(card,label) in enumerate(cards):
    x,y=(i%10)*180,(i//10)*210;sheet.paste(card,(x,y+25));draw.text((x+3,y+5),label,fill='white')
sheet.save(OUT/'ball_audit.jpg')
for seconds in [76,81,87,99,106,110]:
    f=min(players,key=lambda f:abs(f['t']-seconds));cap.set(cv2.CAP_PROP_POS_MSEC,seconds*1000);ok,image=cap.read()
    if not ok:continue
    for p in f['players']:
        x1,y1,x2,y2=map(int,p['box']);color=(120,245,130) if p['team']=='SLO' else (240,185,100) if p['team']=='SRB' else (190,190,190)
        cv2.rectangle(image,(x1,y1),(x2,y2),color,2);cv2.putText(image,f'{p["team"] or "?"} T{p["track"]}',(x1,max(20,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,.7,color,2)
    cv2.imwrite(str(OUT/f'player_audit_{seconds}.jpg'),image)
cap.release()
