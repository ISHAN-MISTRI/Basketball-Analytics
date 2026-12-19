"""Multi-view jersey OCR with evidence, team votes, and explicit abstention."""
import os
from collections import defaultdict, Counter
import csv
import json
from pathlib import Path
import re
os.environ['USE_TF']='0'
os.environ['USE_TORCH']='1'
ROOT=Path(__file__).resolve().parents[1]
import cv2
import numpy as np
import torch
torch.set_num_threads(2)
import easyocr
from PIL import Image, ImageDraw

tracks=json.loads((ROOT/'output/tracks_fixed.json').read_text())
roster={(p['team'],p['jersey']):p['name'] for p in csv.DictReader((ROOT/'data/official_players.csv').open())}
capture=cv2.VideoCapture(str(ROOT/'data/sample_6270_300.mp4'))
candidates=defaultdict(list)
team_votes=defaultdict(Counter)
folder=ROOT/'output/jersey_evidence'
folder.mkdir(exist_ok=True)

def team_signal(image,box):
    x1,y1,x2,y2=map(int,box)
    h,w=y2-y1,x2-x1
    crop=image[max(0,y1+int(h*.25)):y1+int(h*.55),max(0,x1+int(w*.3)):x1+int(w*.7)]
    if crop.size==0:return None,0
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    white=float(np.mean((hsv[:,:,1]<70)&(hsv[:,:,2]>155)))
    dark=float(np.mean((hsv[:,:,2]<110)))
    if white>.45 and dark<.25:return 'SLO',white
    if dark>.5 and white<.25:return 'SRB',dark
    return None,0

for index,frame in enumerate(tracks['frames']):
    if index%4:continue
    capture.set(cv2.CAP_PROP_POS_MSEC,frame['t']*1000)
    ok,image=capture.read()
    if not ok:continue
    for player in frame['players']:
        signal,weight=team_signal(image,player['box'])
        if signal:team_votes[player['track']][signal]+=weight
    for number in frame['jersey_numbers']:
        if number['confidence']<.45:continue
        box=np.array(number['box'])
        cx,cy=(box[:2]+box[2:])/2
        matches=[]
        for player in frame['players']:
            x1,y1,x2,y2=player['box'];w=x2-x1;h=y2-y1
            nx,ny=(cx-x1)/w,(cy-y1)/h
            if .1<nx<.9 and .1<ny<.65:
                matches.append((((nx-.5)**2+(ny-.38)**2),player))
        if not matches:continue
        matches.sort(key=lambda x:x[0])
        if len(matches)>1:continue
        player=matches[0][1]
        x1,y1,x2,y2=map(int,box)
        pad=max(2,int((y2-y1)*.1))
        crop=image[max(0,y1-pad):y2+pad,max(0,x1-pad):x2+pad]
        if crop.size==0 or y2-y1<9 or x2-x1<5:continue
        gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        sharp=float(cv2.Laplacian(gray,cv2.CV_64F).var())
        quality=number['confidence']*np.sqrt((x2-x1)*(y2-y1))*min(sharp/100,3)
        corners=np.concatenate([gray[:pad,:].flatten(),gray[-pad:,:].flatten(),gray[:,:pad].flatten(),gray[:,-pad:].flatten()])
        median=float(np.median(corners))
        if median<100:team_votes[player['track']]['SRB']+=number['confidence']*.5
        elif median>175:team_votes[player['track']]['SLO']+=number['confidence']*.5
        candidates[player['track']].append({'t':frame['t'],'quality':float(quality),'crop':crop,'number_confidence':number['confidence']})
capture.release()
reader=easyocr.Reader(['en'],gpu=False,model_storage_directory=str(ROOT/'models/easyocr'),verbose=False)
# Large front-number close-ups use text localization when the basketball
# number detector does not produce a crop. Wide-shot sponsor logos are excluded.
capture=cv2.VideoCapture(str(ROOT/'data/sample_6270_300.mp4'))
for index,frame in enumerate(tracks['frames']):
    if frame.get('scene_mode')!='closeup' or index%4:continue
    capture.set(cv2.CAP_PROP_POS_MSEC,frame['t']*1000);ok,image=capture.read()
    if not ok:continue
    for player in frame['players']:
        x1,y1,x2,y2=map(int,player['box']);h=y2-y1;w=x2-x1
        torso=image[max(0,y1+int(h*.3)):min(1080,y1+int(h*.85)),max(0,x1+int(w*.15)):min(1920,x1+int(w*.85))]
        if not torso.size:continue
        hsv=cv2.cvtColor(torso,cv2.COLOR_BGR2HSV)
        color_mask=255-cv2.inRange(hsv,np.array([65,45,60]),np.array([115,255,255]))
        for polygon,text,conf in reader.readtext(color_mask,allowlist='0123456789',detail=1,text_threshold=.4,low_text=.2):
            text=str(text).strip()
            if not re.fullmatch(r'\d{1,2}',text) or conf<.75 or not any(key[1]==text for key in roster):continue
            pts=np.array(polygon);a,b=pts.min(axis=0).astype(int);c,d=pts.max(axis=0).astype(int)
            if d-b<30:continue
            crop=torso[max(0,b-5):d+5,max(0,a-5):c+5]
            processed=color_mask[max(0,b-5):d+5,max(0,a-5):c+5]
            candidates[player['track']].append({'t':frame['t'],'quality':float(conf)*(d-b),'crop':crop,'ocr_crop':processed,'number_confidence':float(conf)})
capture.release()
results=[]
cards=[]
for track,views in candidates.items():
    chosen=[]
    for view in sorted(views,key=lambda v:v['quality'],reverse=True):
        if all(abs(view['t']-v['t'])>=(.25 if track>=1000 else .35) for v in chosen):chosen.append(view)
        if len(chosen)==6:break
    votes=Counter();evidence=[]
    for view in chosen:
        crop=view['crop'];gray=view.get('ocr_crop',cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY))
        gray=cv2.resize(gray,None,fx=max(2,64/gray.shape[0]),fy=max(2,64/gray.shape[0]),interpolation=cv2.INTER_CUBIC)
        clean=gray[:max(1,int(gray.shape[0]*.86)),:]
        _,binary=cv2.threshold(clean,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        variants=[gray,cv2.createCLAHE(2,(4,4)).apply(gray),clean,binary,255-binary]
        readings=[]
        for variant in variants:
            readings.extend(reader.recognize(variant,allowlist='0123456789',detail=1,paragraph=False))
        valid=[(str(text).strip(),float(conf)) for _,text,conf in readings if re.fullmatch(r'\d{1,2}',str(text).strip()) and float(conf)>=.55]
        ratio=crop.shape[1]/crop.shape[0]
        valid=[(text,conf) for text,conf in valid if any(key[1]==text for key in roster) and (.18<ratio<1.35 if len(text)==1 else .65<ratio<2.5)]
        votes_by_variant=Counter(text for text,_ in valid)
        best=votes_by_variant.most_common(1)[0][0] if votes_by_variant else None
        reading=max([item for item in valid if item[0]==best],key=lambda item:item[1]) if best and votes_by_variant[best]>=2 else None
        file=f'track_{track}_{view["t"]:.2f}.jpg'
        cv2.imwrite(str(folder/file),crop)
        entry={'time_s':view['t'],'crop_file':'output/jersey_evidence/'+file,'number':reading[0] if reading else None,'confidence':reading[1] if reading else None}
        evidence.append(entry)
        if reading:votes[reading[0]]+=reading[1]
        card=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB));card.thumbnail((150,100));cards.append((card,f'T{track} {reading[0] if reading else "?"} {view["t"]:.1f}s'))
    color=team_votes[track]
    team,weight=color.most_common(1)[0] if color else (None,0)
    team_ratio=weight/sum(color.values()) if color else 0
    if team_ratio<.8:team=None
    number,vote=votes.most_common(1)[0] if votes else (None,0)
    supporting=sum(e['number']==number for e in evidence) if number else 0
    identity=None
    if number and supporting>=2 and vote/sum(votes.values())>=.8:
        compatible=[key for key in roster if key[1]==number and (team is None or key[0]==team)]
        if len(compatible)==1:
            team=compatible[0][0];identity={'player_id':':'.join(compatible[0]),'name':roster[compatible[0]],'jersey':number,'team':team,'method':'multi_view_OCR_and_roster','review_status':'proposed'}
    results.append({'track':track,'team':team,'team_vote_ratio':team_ratio,'team_votes':dict(color),'identity':identity,'ocr_votes':dict(votes),'evidence':evidence})
    print(f'Track {track}: {identity["name"] if identity else "unknown"}, OCR {dict(votes)}, team {team}',flush=True)
rows=(len(cards)+7)//8
sheet=Image.new('RGB',(1280,max(130,rows*130)),'#121b22');draw=ImageDraw.Draw(sheet)
for i,(card,label) in enumerate(cards):
    x,y=(i%8)*160,(i//8)*130;sheet.paste(card,(x,y+25));draw.text((x+3,y+5),label,fill='white')
sheet.save(ROOT/'output/jersey_contact_sheet.jpg')
(ROOT/'output/identity_proposals.json').write_text(json.dumps({'tracks':results,'source':'multi_view_OCR','automatic':True},indent=2),encoding='utf-8')
print(f'{sum(r["identity"] is not None for r in results)} proposed track identities from {len(results)} tracks.',flush=True)
