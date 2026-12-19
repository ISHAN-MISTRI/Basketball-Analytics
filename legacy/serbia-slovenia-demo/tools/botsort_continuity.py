"""Camera-compensated BoT-SORT over cached evidence, with short-gap bridging."""
import json
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import supervision as sv
from trackers import BoTSORTTracker
from scipy.signal import savgol_filter
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/continuity_v2'
raw=[json.loads(line) for line in (ROOT/'output/detection_cache.jsonl').read_text().splitlines()]
old=json.loads((ROOT/'output/tracks_fixed.json').read_text())['frames']
camera=json.loads((OUT/'player_tracks.json').read_text())['frames']
review_path=OUT/'identity_reviews.json' if (OUT/'identity_reviews.json').exists() else ROOT/'data/identity_reviews.json'
reviews=json.loads(review_path.read_text())
floor=json.loads((OUT/'ball_path.json').read_text())['frames'] if (OUT/'ball_path.json').exists() else []

def overlap(a,b):
    a=np.array(a);b=np.array(b);lo=np.maximum(a[:2],b[:2]);hi=np.minimum(a[2:],b[2:]);v=np.prod(np.maximum(0,hi-lo))
    return float(v/(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-v+1e-6))
def build():return BoTSORTTracker(frame_rate=12,lost_track_buffer=45,track_activation_threshold=.4,high_conf_det_threshold=.4,minimum_iou_threshold_first_assoc=.1,minimum_iou_threshold_second_assoc=.08,minimum_iou_threshold_unconfirmed_assoc=.1,enable_cmc=False)
tracker=build();last_scene=None;frames=[];votes=defaultdict(Counter);identity_votes=defaultdict(Counter);identity_times=defaultdict(list)
for frame_index,(source,legacy,cam) in enumerate(zip(raw,old,camera)):
    if legacy['scene']!=last_scene:tracker=build()
    last_scene=legacy['scene'];close=legacy['scene_mode']=='closeup'
    good=[]
    for p in source['players']:
        a,b,c,d=p['box'];h=d-b;w=c-a
        allowed=(h>500 and w>300) if close else (75<h<500 and d<975 and (b+d)/2>350)
        if not close and floor and 'court_boundary_samples' in floor[frame_index]:
            samples=floor[frame_index]['court_boundary_samples'];edge=np.interp((a+c)/2,np.arange(len(samples))*40,samples)
            allowed=allowed and d>=edge-15
        if allowed:good.append(p)
    det=sv.Detections(xyxy=np.array([p['box'] for p in good],np.float32).reshape(-1,4),confidence=np.array([p['confidence'] for p in good]),class_id=np.full(len(good),3)).with_nms(threshold=.45,class_agnostic=True)
    tracked=tracker.update(det,cmc_transform=np.array(cam['camera_affine']))
    players=[]
    for box,tid,confidence in zip(tracked.xyxy,tracked.tracker_id,tracked.confidence):
        if tid<0:continue
        key=legacy['scene']*1000+int(tid)
        matches=sorted([(overlap(box,p['box']),p) for p in cam['players'] if p['source']=='detected'],key=lambda q:q[0],reverse=True)
        if matches and matches[0][0]>.65 and matches[0][1]['team']:votes[key][matches[0][1]['team']]+=1
        for q in legacy['players']:
            if overlap(box,q['box'])<.75:continue
            for review in reviews:
                if review['track']==q['track'] and review['start_s']<=source['t']<=review['end_s']:
                    identity_votes[key][review['player_id']]+=1;identity_times[(key,review['player_id'])].append(source['t'])
        players.append({'track':key,'box':list(map(float,box)),'source':'detected','confidence':float(confidence)})
    frames.append({'t':source['t'],'scene':legacy['scene'],'scene_mode':legacy['scene_mode'],'players':players,'rim':source['rim']})
locations=defaultdict(list)
for i,f in enumerate(frames):
    for j,p in enumerate(f['players']):locations[p['track']].append((i,j))
teams={}
for key,v in votes.items():
    name,count=v.most_common(1)[0]
    if count/sum(v.values())>.75:teams[key]=name
identities={}
for key,v in identity_votes.items():
    pid,count=v.most_common(1)[0]
    if count>=5 and count/sum(v.values())>.9:
        times=identity_times[(key,pid)]
        identities[key]={'player_id':pid,'start_s':min(times),'end_s':max(times),'source':'reviewed_overlap_link','supporting_frames':count};teams[key]=pid.split(':')[0]
for key,indices in locations.items():
    # Fill only bracketed gaps <= 0.25 seconds; never carry a track over a cut.
    additions=[]
    for (i,j),(ni,nj) in zip(indices,indices[1:]):
        if 1<ni-i<=4 and frames[i]['scene']==frames[ni]['scene']:
            a=np.array(frames[i]['players'][j]['box']);b=np.array(frames[ni]['players'][nj]['box'])
            if np.linalg.norm((a[:2]+a[2:]-b[:2]-b[2:])/2)>140:continue
            for k in range(i+1,ni):
                if any(overlap((a+b)/2,p['box'])>.35 for p in frames[k]['players']):continue
                alpha=(k-i)/(ni-i)
                additions.append((k,{'track':key,'box':((1-alpha)*a+alpha*b).tolist(),'source':'interpolated','confidence':.3}))
    for k,p in additions:frames[k]['players'].append(p)
for f in frames:
    for p in f['players']:p['team']=teams.get(p['track'])
for key in locations:
    entries=[(i,j) for i,f in enumerate(frames) for j,p in enumerate(f['players']) if p['track']==key]
    runs=[];run=[]
    for pair in entries:
        if run and pair[0]-run[-1][0]>1:runs.append(run);run=[]
        run.append(pair)
    if run:runs.append(run)
    for run in runs:
        if len(run)<5:continue
        values=np.array([frames[i]['players'][j]['box'] for i,j in run]);smoothed=savgol_filter(values,5,2,axis=0)
        for (i,j),b in zip(run,smoothed):frames[i]['players'][j]['box']=b.tolist()
result={'frames':frames,'identities':identities,'team_votes':{k:dict(v) for k,v in votes.items()},'source':'BoT-SORT with precomputed camera motion, bounded interpolation and smoothing','prediction_limit_s':.25}
(OUT/'player_tracks_final.json').write_text(json.dumps(result))
print(json.dumps({'unique_tracks':len(locations),'identities':identities,'first_15s_ids':len({p['track'] for f in frames if f['t']<90 for p in f['players']})}))
