"""Detect anchor line intersections and register the floor to a FIBA court."""
import json
from pathlib import Path
import cv2
import numpy as np
from court_geometry import project,refine_intersections,LANDMARKS,court_lines
from continuity_common import wood_boundary
cv2.setNumThreads(2)
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/court_v3';OUT.mkdir(exist_ok=True)
config=json.loads((ROOT/'data/court_anchors.json').read_text())
raw=[json.loads(x) for x in (ROOT/'output/detection_cache.jsonl').read_text().splitlines()]
tracks=json.loads((ROOT/'output/continuity_v2/player_tracks_final.json').read_text())['frames']
sift=cv2.SIFT_create(nfeatures=2500,contrastThreshold=.025);matcher=cv2.BFMatcher()

def features(image,people):
    mask=np.zeros(image.shape[:2],np.uint8);edge=wood_boundary(image)
    for x,y in enumerate(edge):mask[max(420,int(y)-5):920,x]=255
    for p in people:
        a,b,c,d=map(int,p['box']);cv2.rectangle(mask,(a-15,b-15),(c+15,d+15),0,-1)
    gray=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(1280,720));mask=cv2.resize(mask,(1280,720),interpolation=cv2.INTER_NEAREST)
    return sift.detectAndCompute(gray,mask)

anchors=[]
for a in config['anchors']:
    im=cv2.imread(str(OUT/f'raw_{a["t"]}.jpg'));nearest=min(raw,key=lambda f:abs(f['t']-a['t']))
    points=refine_intersections(im,a['points'])
    h,_=cv2.findHomography(np.array([p['image'] for p in points],float),np.array([p['court'] for p in points],float),0)
    kp,desc=features(im,nearest['players']);anchors.append({'t':a['t'],'points':points,'h':h,'kp':kp,'desc':desc})
    print('Anchor',a['t'],[(p['id'],p['image'],p['source']) for p in points],flush=True)

cap=cv2.VideoCapture(str(ROOT/'data/sample_6270_300.mp4'));cap.set(cv2.CAP_PROP_POS_MSEC,75000);cursor=3750;result=[]
for i,(f,tr) in enumerate(zip(raw,tracks)):
    target=round(f['t']*50)
    while cursor<target:cap.grab();cursor+=1
    ok,im=cap.read();cursor+=1
    if not ok:raise RuntimeError(f['t'])
    row={'t':f['t'],'scene':tr['scene'],'status':'unavailable','homography':None,'keypoints':[]}
    if tr['scene_mode']=='wide':
        kp,desc=features(im,f['players']);options=[]
        for a in anchors:
            if abs(f['t']-a['t'])<.001:
                options.append((10000,a['h'],a,{'inliers':None,'median_error_px':0,'method':'reviewed_anchor_with_line_detection'}));continue
            if desc is None or a['desc'] is None:continue
            pairs=matcher.knnMatch(a['desc'],desc,k=2);good=[p[0] for p in pairs if len(p)==2 and p[0].distance<.72*p[1].distance]
            if len(good)<12:continue
            src=np.float32([a['kp'][m.queryIdx].pt for m in good])*1.5;dst=np.float32([kp[m.trainIdx].pt for m in good])*1.5
            transform,inliers=cv2.findHomography(src,dst,cv2.RANSAC,3,maxIters=2000,confidence=.995)
            if transform is None:continue
            kept=inliers.ravel().astype(bool);n=int(kept.sum());ratio=n/len(good)
            if n<12 or ratio<.45:continue
            area=cv2.contourArea(cv2.convexHull(dst[kept]));err=float(np.median(np.linalg.norm(project(src[kept],transform)-dst[kept],axis=1)))
            if area<14000 or err>2.5:continue
            h=a['h']@np.linalg.inv(transform);h/=h[2,2]
            # Reject degenerate/reflected plane mappings.
            test=project([[800,650],[1100,650],[800,800]],h)
            if not np.isfinite(test).all() or np.max(np.abs(test))>150:continue
            options.append((n*ratio/(1+err)-abs(f['t']-a['t'])*.15,h,a,{'inliers':n,'matches':len(good),'inlier_ratio':ratio,'floor_support_area_px2':area,'median_error_px':err,'method':'floor_SIFT_RANSAC'}))
        if options:
            _,h,a,quality=max(options,key=lambda x:x[0]);inverse=np.linalg.inv(h)
            points=project(list(LANDMARKS.values()),inverse)
            row.update(status='calibrated',homography=h.tolist(),anchor_t=a['t'],quality=quality,keypoints=[{'id':name,'image':p.tolist(),'court':LANDMARKS[name],'source':'registered_landmark'} for name,p in zip(LANDMARKS,points) if 0<=p[0]<1920 and 420<=p[1]<920])
    result.append(row)
    if i%60==0:print(f'Court calibration {i}/{len(raw)}; valid {sum(r["status"]=="calibrated" for r in result)}',flush=True)
    if i%36==0 or i in [84,372,396,408,420,432,468]:
        if row['homography']:
            inv=np.linalg.inv(row['homography'])
            for line in court_lines():
                pts=project(line,inv)
                if np.isfinite(pts).all() and np.max(np.abs(pts))<10000:cv2.polylines(im,[pts.astype(np.int32)],False,(255,160,50),2,cv2.LINE_AA)
            for p in row['keypoints']:
                x,y=map(int,p['image']);cv2.circle(im,(x,y),6,(0,220,255),-1)
        cv2.imwrite(str(OUT/f'calibration_{i:03}.jpg'),im)
cap.release()
payload={'frames':result,'anchors':[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in a.items() if k not in ('kp','desc')} for a in anchors],'method':config['method'],'dimensions_source':config['dimensions_source'],'valid_frames':sum(r['status']=='calibrated' for r in result),'total_frames':len(result),'limitations':'Review-assisted starting calibration; automatic floor registration, not a trained semantic landmark model. Coordinates are approximate; closeups and failed matches withheld.'}
(OUT/'court_calibration.json').write_text(json.dumps(payload));print({k:payload[k] for k in ['valid_frames','total_frames']})
