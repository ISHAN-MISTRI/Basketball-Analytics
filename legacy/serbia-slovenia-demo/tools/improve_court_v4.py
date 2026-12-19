"""Repair difficult camera views, smooth planar registration, retain all provenance."""
import copy,json
from pathlib import Path
import cv2
import numpy as np
from scipy.signal import savgol_filter
from court_geometry import project,LANDMARKS,refine_intersections,court_lines
from continuity_common import wood_boundary
cv2.setNumThreads(2)
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/court_v4'
data=json.loads((ROOT/'output/court_v3/court_map.json').read_text());rows=copy.deepcopy(data['frames'])
raw=[json.loads(x) for x in (ROOT/'output/detection_cache.jsonl').read_text().splitlines()]
reviews=json.loads((ROOT/'data/court_anchors_v4.json').read_text())
sift=cv2.SIFT_create(nfeatures=2500,contrastThreshold=.02);matcher=cv2.BFMatcher()
def features(im,players):
    mask=np.zeros(im.shape[:2],np.uint8);edge=wood_boundary(im)
    for x,y in enumerate(edge):mask[max(420,int(y)-5):920,x]=255
    for q in players:
        a,b,c,d=map(int,q['box']);cv2.rectangle(mask,(a-15,b-15),(c+15,d+15),0,-1)
    return sift.detectAndCompute(cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(1280,720)),cv2.resize(mask,(1280,720),interpolation=cv2.INTER_NEAREST))
anchors=[]
for a in reviews['anchors']:
    im=cv2.imread(str(OUT/f'raw_{a["t"]:g}.jpg'));f=min(raw,key=lambda f:abs(f['t']-a['t']));points=refine_intersections(im,a['points'])
    h,_=cv2.findHomography(np.array([p['image'] for p in points],float),np.array([p['court'] for p in points],float),0)
    kp,desc=features(im,f['players']);anchors.append({**a,'points':points,'h':h,'kp':kp,'desc':desc})
cap=cv2.VideoCapture(str(ROOT/'data/sample_6270_300.mp4'));cap.set(cv2.CAP_PROP_POS_MSEC,75000);cursor=3750
for i,(f,row) in enumerate(zip(raw,rows)):
    target=round(f['t']*50)
    while cursor<target:cap.grab();cursor+=1
    ok,im=cap.read();cursor+=1
    if not ok:raise RuntimeError(f['t'])
    if 95<=f['t']<=102:
        kp,desc=features(im,f['players']);options=[]
        for a in anchors:
            if abs(f['t']-a['t'])<.001:options.append((10000,a['h'],a['t'],{'method':'additional_reviewed_anchor','inliers':None}));continue
            if desc is None or a['desc'] is None:continue
            pairs=matcher.knnMatch(a['desc'],desc,k=2);good=[p[0] for p in pairs if len(p)==2 and p[0].distance<.72*p[1].distance]
            if len(good)<12:continue
            src=np.float32([a['kp'][m.queryIdx].pt for m in good])*1.5;dst=np.float32([kp[m.trainIdx].pt for m in good])*1.5
            transform,keep=cv2.findHomography(src,dst,cv2.RANSAC,3)
            if transform is None:continue
            keep=keep.ravel().astype(bool);n=int(keep.sum());ratio=n/len(good)
            if n<12 or ratio<.45 or cv2.contourArea(cv2.convexHull(dst[keep]))<14000:continue
            error=float(np.median(np.linalg.norm(project(src[keep],transform)-dst[keep],axis=1)))
            if error>2.5:continue
            h=a['h']@np.linalg.inv(transform);h/=h[2,2]
            options.append((n*ratio/(1+error),h,a['t'],{'method':'additional_anchor_floor_SIFT_RANSAC','inliers':n,'inlier_ratio':ratio,'median_error_px':error}))
        if options:
            _,h,t,q=max(options,key=lambda x:x[0]);row.update(homography=h.tolist(),status='additional_anchor',anchor_t=t,quality=q);row.pop('flow_age_s',None)
    if i%120==0:print('Additional-anchor recovery',i,flush=True)
cap.release()
# Only short gaps bracketed by the same camera scene can be interpolated.
pixels=np.array([[600,500],[1300,500],[1300,850],[600,850]],float)
valid=[i for i,r in enumerate(rows) if r['homography'] is not None]
for a,b in zip(valid,valid[1:]):
    if b-a<=1 or rows[b]['t']-rows[a]['t']>.75 or rows[a]['scene']!=rows[b]['scene']:continue
    start=project(pixels,rows[a]['homography']);end=project(pixels,rows[b]['homography'])
    if np.max(np.linalg.norm(end-start,axis=1))>5:continue
    for i in range(a+1,b):
        u=(rows[i]['t']-rows[a]['t'])/(rows[b]['t']-rows[a]['t']);h,_=cv2.findHomography(pixels,(1-u)*start+u*end,0)
        rows[i].update(homography=h.tolist(),status='bracketed_camera_interpolation',anchor_t=rows[a]['anchor_t'],quality={'method':'same_scene_bracketed_interpolation','start_s':rows[a]['t'],'end_s':rows[b]['t']})
# Regularize the mapping in point space, rather than averaging homography coefficients.
before=copy.deepcopy(rows);runs=[];run=[]
for i,r in enumerate(rows):
    if r['homography'] is None or (run and r['scene']!=rows[run[-1]]['scene']):
        if run:runs.append(run);run=[]
    if r['homography'] is not None:run.append(i)
if run:runs.append(run)
changes=[]
for run in runs:
    if len(run)<7:continue
    values=np.array([project(pixels,rows[i]['homography']) for i in run]);smooth=savgol_filter(values,7,2,axis=0)
    for k,i in enumerate(run):
        delta=smooth[k]-values[k];largest=float(np.max(np.linalg.norm(delta,axis=1)))
        # Limit the correction to 0.20 court metres at these reference locations.
        if largest>.20:delta*=.20/largest
        h,_=cv2.findHomography(pixels,values[k]+delta,0)
        rows[i]['homography']=h.tolist();rows[i]['smoothing_max_adjustment_m']=min(.20,largest);changes.append(min(.20,largest))
cap=cv2.VideoCapture(str(ROOT/'data/sample_6270_300.mp4'));cap.set(cv2.CAP_PROP_POS_MSEC,75000);cursor=3750
for i,(f,row) in enumerate(zip(raw,rows)):
    target=round(f['t']*50)
    while cursor<target:cap.grab();cursor+=1
    ok,im=cap.read();cursor+=1
    if not ok:raise RuntimeError(f['t'])
    row['keypoints']=[]
    if row['homography'] is not None:
        inv=np.linalg.inv(row['homography']);points=project(list(LANDMARKS.values()),inv);seeds=[]
        for name,p in zip(LANDMARKS,points):
            if not(25<p[0]<1895 and 440<p[1]<915):continue
            if any(q['box'][0]-10<p[0]<q['box'][2]+10 and q['box'][1]-10<p[1]<q['box'][3]+10 for q in f['players']):continue
            seeds.append({'id':name,'image':p.tolist(),'court':LANDMARKS[name]})
        for p in refine_intersections(im,seeds):
            p['source']='line_intersection_detected' if p['source']=='line_intersection_detected' else 'registered_projection';row['keypoints'].append(p)
    if i%36==0 or i in [102,252,270,288,294,300,306,312,348,372,384,396]:
        if row['homography'] is not None:
            for line in court_lines():
                p=project(line,np.linalg.inv(row['homography']))
                if np.isfinite(p).all() and np.max(np.abs(p))<10000:cv2.polylines(im,[p.astype(np.int32)],False,(255,170,50),2,cv2.LINE_AA)
        cv2.imwrite(str(OUT/f'calibration_{i:03}.jpg'),im)
cap.release()
checks=[]
for q in reviews['held_out_checks']:
    f=min(rows,key=lambda f:abs(f['t']-q['t']));old=min(data['frames'],key=lambda f:abs(f['t']-q['t']))
    def error(r):return float(np.linalg.norm(project([q['court']],np.linalg.inv(r['homography']))[0]-q['image'])) if r['homography'] is not None else None
    checks.append({**q,'before_error_px':error(old),'after_error_px':error(f)})
data.update(frames=rows,valid_frames=sum(r['homography'] is not None for r in rows),line_detection_count=sum(p['source']=='line_intersection_detected' for r in rows for p in r['keypoints']),additional_anchors=[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in a.items() if k not in ('kp','desc')} for a in anchors],held_out_checks=checks,smoothing={'window_frames':7,'maximum_adjustment_m':.20,'median_adjustment_m':float(np.median(changes))},previous_valid_frames=422)
(OUT/'court_map.json').write_text(json.dumps(data));print(json.dumps({'valid_frames':data['valid_frames'],'checks':checks,'smoothing':data['smoothing']}))
