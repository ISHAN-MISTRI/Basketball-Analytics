"""Camera-compensated, color-aware tracks with bounded gap predictions."""
import json
from pathlib import Path
from collections import Counter,defaultdict
import cv2
cv2.setNumThreads(2)
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/continuity_v2';OUT.mkdir(exist_ok=True)
raw=[json.loads(line) for line in (ROOT/'output/detection_cache.jsonl').read_text().splitlines()]
old=json.loads((ROOT/'output/tracks_fixed.json').read_text())['frames']
reviews=json.loads((ROOT/'data/identity_reviews.json').read_text())
cap=cv2.VideoCapture(str(ROOT/'data/sample_6270_300.mp4'))
source_fps=cap.get(cv2.CAP_PROP_FPS)
cap.set(cv2.CAP_PROP_POS_MSEC,raw[0]['t']*1000)
cursor=round(raw[0]['t']*source_fps)

def iou(a,b):
    l=np.maximum(a[:2],b[:2]);r=np.minimum(a[2:],b[2:]);inter=np.prod(np.maximum(0,r-l))
    return float(inter/(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter+1e-6))

def feature(image,box):
    x1,y1,x2,y2=map(int,box);h=y2-y1;w=x2-x1
    crop=image[max(0,y1+int(h*.2)):y1+int(h*.58),max(0,x1+int(w*.2)):x1+int(w*.8)]
    if not crop.size:return np.array([.3,.3])
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    return np.array([np.mean((hsv[:,:,1]<80)&(hsv[:,:,2]>145)),np.mean(hsv[:,:,2]<110)])

def team(f):
    if f[0]>.4 and f[0]>f[1]*1.7:return 'SLO'
    if f[1]>.45 and f[1]>f[0]*1.7:return 'SRB'
    return None

def warp(box,matrix):
    points=np.array([[box[0],box[1]],[box[2],box[3]]],np.float32)
    points=cv2.transform(points[None],matrix)[0]
    return np.r_[points[0],points[1]]

tracks={};next_id=1;frames=[];last_gray=None;last_scene=None;previous_boxes=[];id_votes=defaultdict(Counter)
for index,(source,previous) in enumerate(zip(raw,old)):
    t=source['t'];target=round(t*source_fps)
    while cursor<target:cap.grab();cursor+=1
    ok,image=cap.read();cursor+=1
    if not ok:raise RuntimeError(t)
    gray=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(960,540))
    matrix=np.array([[1.,0,0],[0,1.,0]])
    if last_scene!=previous['scene']:
        tracks={};last_gray=None
    if last_gray is not None:
        mask=np.full(last_gray.shape,255,np.uint8);mask[455:]=0
        for box in previous_boxes:
            a,b,c,d=(np.array(box)/2).astype(int);cv2.rectangle(mask,(max(0,a-10),max(0,b-10)),(min(959,c+10),min(539,d+10)),0,-1)
        pts=cv2.goodFeaturesToTrack(last_gray,150,.02,12,mask=mask)
        if pts is not None and len(pts)>=12:
            moved,status,_=cv2.calcOpticalFlowPyrLK(last_gray,gray,pts,None,winSize=(21,21),maxLevel=3)
            good=status.ravel()==1
            if good.sum()>=12:
                fitted,inliers=cv2.estimateAffinePartial2D(pts[good],moved[good],method=cv2.RANSAC,ransacReprojThreshold=2)
                if fitted is not None and inliers.sum()>=10 and .9<np.hypot(fitted[0,0],fitted[0,1])<1.1:
                    matrix=fitted;matrix[:,2]*=2
    good=[]
    for p in source['players']:
        b=p['box'];h=b[3]-b[1];w=b[2]-b[0]
        valid=(h>500 and w>300) if previous['scene_mode']=='closeup' else (75<h<500 and b[3]<975 and (b[1]+b[3])/2>350)
        if valid:good.append(p)
    # Class-agnostic NMS: actions are observations of people, not new people.
    selected=[]
    for p in sorted(good,key=lambda p:p['confidence'],reverse=True):
        if all(iou(np.array(p['box']),np.array(q['box']))<.45 for q in selected):selected.append(p)
    boxes=[np.array(p['box']) for p in selected];features=[feature(image,b) for b in boxes]
    keys=list(tracks);predicted={}
    for key in keys:
        track=tracks[key];dt=t-track['t'];b=warp(track['box'],matrix)
        b+=np.tile(track['velocity']*min(dt,.2),2);predicted[key]=b
    cost=np.full((len(keys),len(boxes)),100.)
    for i,key in enumerate(keys):
        track=tracks[key];b=predicted[key]
        for j,box in enumerate(boxes):
            scale=max(60,(b[3]-b[1]+box[3]-box[1])/2)
            dist=np.linalg.norm((b[:2]+b[2:]-box[:2]-box[2:])/2)/scale
            overlap=iou(b,box);color=np.linalg.norm(track['feature']-features[j])
            opposite=team(track['feature']) and team(features[j]) and team(track['feature'])!=team(features[j])
            if dist>1.15 or opposite:continue
            cost[i,j]=.55*(1-overlap)+.3*dist+.4*color
    matched_tracks=set();matched_dets=set();observations=[]
    if cost.size:
        rows,cols=linear_sum_assignment(cost)
        for i,j in zip(rows,cols):
            if cost[i,j]>.85:continue
            key=keys[i];track=tracks[key];old_box=warp(track['box'],matrix);dt=max(.001,t-track['t'])
            velocity=((boxes[j][:2]+boxes[j][2:]-old_box[:2]-old_box[2:])/2)/dt
            track['velocity']=.5*track['velocity']+.5*np.clip(velocity,-700,700)
            track['feature']=.85*track['feature']+.15*features[j]
            track['box']=boxes[j];track['t']=t;track['last_seen']=t
            matched_tracks.add(key);matched_dets.add(j)
            observations.append({'track':key,'box':boxes[j].tolist(),'team':team(track['feature']),'source':'detected','confidence':selected[j]['confidence']})
    for j,box in enumerate(boxes):
        if j in matched_dets:continue
        key=next_id;next_id+=1
        tracks[key]={'box':box,'velocity':np.zeros(2),'feature':features[j],'t':t,'last_seen':t}
        observations.append({'track':key,'box':box.tolist(),'team':team(features[j]),'source':'detected','confidence':selected[j]['confidence']})
    for key in keys:
        if key in matched_tracks:continue
        track=tracks[key];age=t-track['last_seen']
        if age>.7:
            del tracks[key];continue
        track['box']=predicted[key];track['t']=t
        if age<=.25:
            observations.append({'track':key,'box':predicted[key].tolist(),'team':team(track['feature']),'source':'predicted','prediction_age_s':age,'confidence':max(0,1-age/.3)})
    # Link legacy reviewed intervals only through a unique high-overlap observation.
    for p in observations:
        if p['source']!='detected':continue
        for q in previous['players']:
            if iou(np.array(p['box']),np.array(q['box']))<.7:continue
            for review in reviews:
                if q['track']==review['track'] and review['start_s']<=t<=review['end_s']:
                    if p['team'] and p['team']!=review['team']:continue
                    id_votes[p['track']][review['player_id']]+=1
    frames.append({'t':t,'scene':previous['scene'],'scene_mode':previous['scene_mode'],'camera_affine':matrix.tolist(),'players':observations,'ball':source['ball'],'rim':source['rim']})
    last_gray=gray;last_scene=previous['scene'];previous_boxes=[p['box'] for p in observations]
    if index%120==0:print(f'Associated {index}/{len(raw)} frames',flush=True)
cap.release()
# Smooth within short continuous track runs, never across camera cuts.
locations=defaultdict(list)
for i,frame in enumerate(frames):
    for j,p in enumerate(frame['players']):locations[p['track']].append((i,j))
for indices in locations.values():
    runs=[];run=[]
    for ij in indices:
        if run and ij[0]-run[-1][0]>2:runs.append(run);run=[]
        run.append(ij)
    if run:runs.append(run)
    for run in runs:
        if len(run)<5:continue
        values=np.array([frames[i]['players'][j]['box'] for i,j in run])
        smooth=savgol_filter(values,min(5,len(run)//2*2-1),2,axis=0)
        for (i,j),box in zip(run,smooth):frames[i]['players'][j]['box']=box.tolist()
identities={}
for key,votes in id_votes.items():
    pid,count=votes.most_common(1)[0]
    if count>=5 and count/sum(votes.values())>.9:identities[key]={'player_id':pid,'supporting_frames':count,'source':'reviewed_identity_associated_by_overlap'}
result={'frames':frames,'identities':identities,'track_count':next_id-1,'prediction_limit_s':.25,'source':'camera_compensated_color_aware_association'}
(OUT/'player_tracks.json').write_text(json.dumps(result),encoding='utf-8')
print(json.dumps({'tracks':next_id-1,'linked_reviewed_identities':identities}))
