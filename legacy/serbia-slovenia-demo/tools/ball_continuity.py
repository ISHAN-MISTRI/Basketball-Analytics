"""Motion-gated ball detections + forward/backward optical flow, with abstention."""
import json
from pathlib import Path
import cv2
cv2.setNumThreads(2)
import numpy as np
from continuity_common import ball_appearance,wood_boundary,on_court
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/continuity_v2';OUT.mkdir(exist_ok=True)
raw=[json.loads(line) for line in (ROOT/'output/detection_cache.jsonl').read_text().splitlines()]
if (OUT/'ball_roi.json').exists():
    additions=json.loads((OUT/'ball_roi.json').read_text())
    for frame in raw:frame['ball'].extend(additions.get(str(frame['t']),[]))
if (OUT/'ball_grid.json').exists():
    additions=json.loads((OUT/'ball_grid.json').read_text())
    for frame in raw:frame['ball'].extend(additions.get(str(frame['t']),[]))
scenes=json.loads((ROOT/'output/tracks_fixed.json').read_text())['frames']
cap=cv2.VideoCapture(str(ROOT/'data/sample_6270_300.mp4'))
source_fps=cap.get(cv2.CAP_PROP_FPS);cap.set(cv2.CAP_PROP_POS_MSEC,raw[0]['t']*1000);cursor=round(raw[0]['t']*source_fps)

def crop_at(image,point,radius=16):
    x,y=np.rint(point).astype(int)
    if x-radius<0 or y-radius<0 or x+radius>=image.shape[1] or y+radius>=image.shape[0]:return None
    return image[y-radius:y+radius+1,x-radius:x+radius+1]

def hist_similarity(a,b):
    if a is None or b is None:return 0.
    ha=cv2.calcHist([cv2.cvtColor(a,cv2.COLOR_BGR2HSV)],[0,1],None,[12,8],[0,180,0,256])
    hb=cv2.calcHist([cv2.cvtColor(b,cv2.COLOR_BGR2HSV)],[0,1],None,[12,8],[0,180,0,256])
    return float(np.sum(ha*hb)/(np.linalg.norm(ha)*np.linalg.norm(hb)+1e-6))

center=None;velocity=np.zeros(2);last_detection=-100;last_supported=-100;last_gray=None;last_image=None;last_scene=None;last_t=None;result=[]
for index,(frame,scene) in enumerate(zip(raw,scenes)):
    t=frame['t'];target=round(t*source_fps)
    while cursor<target:cap.grab();cursor+=1
    ok,image=cap.read();cursor+=1
    if not ok:raise RuntimeError(t)
    gray=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(960,540))
    boundary=wood_boundary(image)
    live_players=[q for q in frame['players'] if 75<q['box'][3]-q['box'][1]<500 and q['box'][3]<975 and on_court(q['box'],boundary)]
    def plausible_position(p):
        # Reject faces and spectator signage even when a crop detector is confident.
        face=any(q['box'][0]<p[0]<q['box'][2] and q['box'][1]<p[1]<q['box'][1]+.20*(q['box'][3]-q['box'][1]) for q in live_players)
        body=any(q['box'][0]-65<p[0]<q['box'][2]+65 and q['box'][1]-20<p[1]<q['box'][3]+50 for q in live_players)
        basket=any(abs(p[0]-(q['box'][0]+q['box'][2])/2)<110 and abs(p[1]-(q['box'][1]+q['box'][3])/2)<110 for q in frame['rim'])
        return not face and (body or (basket and t-last_supported<.25))
    if scene['scene']!=last_scene or scene['scene_mode']=='closeup':center=None;last_gray=None
    dt=t-last_t if last_t is not None else 1/12
    prediction=center+velocity*dt if center is not None else None
    flow_point=None;flow_quality=None
    if center is not None and last_gray is not None:
        offsets=np.array([[0,0],[-3,-3],[3,-3],[-3,3],[3,3]],np.float32)
        points=(center/2+offsets).astype(np.float32).reshape(-1,1,2)
        moved,valid,error=cv2.calcOpticalFlowPyrLK(last_gray,gray,points,None,winSize=(21,21),maxLevel=3)
        back,back_valid,_=cv2.calcOpticalFlowPyrLK(gray,last_gray,moved,None,winSize=(21,21),maxLevel=3)
        fb=np.linalg.norm(back-points,axis=2).ravel()
        good=(valid.ravel()==1)&(back_valid.ravel()==1)&(fb<1.2)
        if good.sum()>=3:
            shift=np.median((moved-points).reshape(-1,2)[good],axis=0)*2
            candidate=center+shift
            similarity=hist_similarity(crop_at(last_image,center),crop_at(image,candidate))
            texture=crop_at(image,candidate)
            contrast=float(cv2.cvtColor(texture,cv2.COLOR_BGR2GRAY).std()) if texture is not None else 0
            near_face=any(q['box'][0]<candidate[0]<q['box'][2] and q['box'][1]<candidate[1]<q['box'][1]+.2*(q['box'][3]-q['box'][1]) for q in live_players)
            threshold=.07 if t-last_detection<.3 and not near_face else .14
            if similarity>.72 and contrast>16 and 160<candidate[1]<970 and np.linalg.norm(shift)<260 and ball_appearance(image,candidate,threshold) and plausible_position(candidate):
                flow_point=candidate;flow_quality={'fb_error_px':float(np.median(fb[good]))*2,'appearance_similarity':similarity}
    candidates=[]
    for ball in frame['ball']:
        if ball['class_id']!=0 or ball['confidence']<.26:continue
        a,b,c,d=ball['box'];p=np.array([(a+c)/2,(b+d)/2])
        if not(160<p[1]<970 and 12<c-a<65 and 12<d-b<65):continue
        near_player=any(q['box'][0]-65<p[0]<q['box'][2]+65 and q['box'][1]-90<p[1]<q['box'][3]+50 for q in live_players)
        near_rim=any(abs(p[0]-(q['box'][0]+q['box'][2])/2)<220 and abs(p[1]-(q['box'][1]+q['box'][3])/2)<220 for q in frame['rim'])
        if not plausible_position(p) or not ball_appearance(image,p,.04 if ball['confidence']>.65 else .14):continue
        reference=flow_point if flow_point is not None else prediction
        distance=float(np.linalg.norm(p-reference)) if reference is not None else 0
        if reference is not None and t-last_supported<.4 and distance>150:continue
        score=ball['confidence']-.003*distance
        candidates.append((score,p,ball['confidence']))
    measured=None;status='unknown';confidence=0.;evidence=None
    if candidates and scene['scene_mode']!='closeup':
        score,measured,confidence=max(candidates,key=lambda item:item[0]);status='detected';last_detection=t;evidence={'detector_confidence':confidence}
    elif flow_point is not None and t-last_detection<=.7 and scene['scene_mode']!='closeup':
        measured=flow_point;status='image_tracked';confidence=.65;evidence=flow_quality
    if measured is not None:
        if center is not None:
            change=(measured-center)/max(.001,dt)
            velocity=.45*velocity+.55*np.clip(change,-2400,2400)
            center=.85*measured+.15*(flow_point if flow_point is not None else measured)
        else:center=measured;velocity=np.zeros(2)
        last_supported=t
    elif center is not None and t-last_supported<=.17 and scene['scene_mode']!='closeup':
        center=prediction;status='predicted';confidence=.25;evidence={'gap_s':t-last_supported}
    else:center=None;velocity=np.zeros(2)
    if center is not None and (not(0<=center[0]<1920 and 0<=center[1]<1080) or not plausible_position(center)):
        center=None;velocity=np.zeros(2);status='unknown';confidence=0.;evidence=None
    result.append({'t':t,'scene':scene['scene'],'point':center.tolist() if center is not None else None,'status':status,'confidence':confidence,'evidence':evidence,'court_boundary_samples':boundary[::40].tolist()})
    last_gray=gray;last_image=image;last_scene=scene['scene'];last_t=t
    if index%120==0:print(f'Ball continuity {index}/{len(raw)}',flush=True)
cap.release()
supported=[i for i,r in enumerate(result) if r['status'] in ('detected','image_tracked')]
for left,right in zip(supported,supported[1:]):
    if right-left<=1 or right-left>4 or result[left]['scene']!=result[right]['scene']:continue
    a=np.array(result[left]['point']);b=np.array(result[right]['point'])
    if np.linalg.norm(b-a)>450:continue
    for i in range(left+1,right):
        alpha=(i-left)/(right-left)
        result[i]['point']=((1-alpha)*a+alpha*b).tolist();result[i]['status']='interpolated';result[i]['confidence']=.3;result[i]['evidence']={'bracket_start_s':result[left]['t'],'bracket_end_s':result[right]['t']}
counts={state:sum(r['status']==state for r in result) for state in ['detected','image_tracked','predicted','interpolated','unknown']}
(OUT/'ball_path.json').write_text(json.dumps({'frames':result,'counts':counts,'maximum_prediction_s':.17,'maximum_flow_without_detection_s':.7,'maximum_interpolation_span_s':1/3},indent=2))
print(counts,flush=True)
