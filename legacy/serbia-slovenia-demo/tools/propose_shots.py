"""Temporal near-rim proposals from raw detections; no official data is read."""
import json
from pathlib import Path
import math
ROOT=Path(__file__).resolve().parents[1]
frames=[json.loads(line) for line in (ROOT/'output/detection_cache.jsonl').read_text().splitlines()]
active=None;events=[];cooldown=-1
for frame in frames:
    time_s=frame['t']
    rims=[r for r in frame['rim'] if r['confidence']>=.35 and 30<r['box'][2]-r['box'][0]<180 and 150<sum(r['box'][1::2])/2<650]
    if active and time_s-active['last_seen']>1.1:
        active['end_s']=active['last_seen'];events.append(active);active=None;cooldown=time_s+.45
    if not rims or time_s<cooldown:continue
    rim=max(rims,key=lambda r:r['confidence']);x1,y1,x2,y2=rim['box'];rx,ry=(x1+x2)/2,(y1+y2)/2;rw=x2-x1
    near=[]
    for ball in frame['ball']:
        if ball['class_id']!=0 or ball['confidence']<.35:continue
        a,b,c,d=ball['box'];bx,by=(a+c)/2,(b+d)/2
        if 8<c-a<rw*.85 and 8<d-b<rw*.85 and abs(bx-rx)<rw*2.2 and ry-200<by<ry+160:
            near.append({'t':time_s,'ball_box':ball['box'],'confidence':ball['confidence'],'rim_box':rim['box'],'above':by<ry-15})
    if not near:continue
    evidence=max(near,key=lambda n:n['confidence'])
    if active is None and evidence['above']:
        active={'id':f'proposal-{len(events)+1}','start_s':time_s,'last_seen':time_s,'evidence':[evidence],'source':'temporal_ball_rim_detector','outcome':None,'player_id':None,'review_status':'pending'}
    elif active:
        active['last_seen']=time_s;active['evidence'].append(evidence)
if active:
    active['end_s']=active['last_seen'];events.append(active)
# Require evidence from multiple observed frames; single-frame detector flashes
# never become attempts or outcomes.
accepted=[event for event in events if len(event['evidence'])>=2]
(ROOT/'output/shot_proposals.json').write_text(json.dumps({'source':'video_detections_only','proposals':accepted,'automatic_outcomes':False},indent=2))
print(f'{len(accepted)} temporal shot proposals; outcomes and shooter attribution require review.')
