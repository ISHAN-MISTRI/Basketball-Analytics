"""Bridge short registration gaps with measured floor flow, detect visible corners."""
import json
from pathlib import Path
import cv2
import numpy as np
from court_geometry import LANDMARKS,project,refine_intersections,court_lines
from continuity_common import wood_boundary
cv2.setNumThreads(2)
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/court_v3'
data=json.loads((OUT/'court_calibration.json').read_text());rows=data['frames']
raw=[json.loads(x) for x in (ROOT/'output/detection_cache.jsonl').read_text().splitlines()]
cap=cv2.VideoCapture(str(ROOT/'data/sample_6270_300.mp4'));cap.set(cv2.CAP_PROP_POS_MSEC,75000);cursor=3750
previous=None;previous_mask=None;transforms=[None];previous_scene=None
for i,(f,row) in enumerate(zip(raw,rows)):
    target=round(f['t']*50)
    while cursor<target:cap.grab();cursor+=1
    ok,im=cap.read();cursor+=1
    if not ok:raise RuntimeError(f['t'])
    gray=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(960,540));mask=np.zeros((1080,1920),np.uint8);edge=wood_boundary(im)
    for x,y in enumerate(edge):mask[max(420,int(y)):920,x]=255
    for p in f['players']:
        a,b,c,d=map(int,p['box']);cv2.rectangle(mask,(a-20,b-20),(c+20,d+20),0,-1)
    mask=cv2.resize(mask,(960,540),interpolation=cv2.INTER_NEAREST)
    if i:
        transform=None
        if row['scene']==previous_scene:
            pts=cv2.goodFeaturesToTrack(previous,500,.015,12,mask=previous_mask)
            if pts is not None and len(pts)>=16:
                moved,good,_=cv2.calcOpticalFlowPyrLK(previous,gray,pts,None,winSize=(25,25),maxLevel=3)
                back,back_good,_=cv2.calcOpticalFlowPyrLK(gray,previous,moved,None,winSize=(25,25),maxLevel=3)
                use=(good.ravel()>0)&(back_good.ravel()>0)&(np.linalg.norm((back-pts).reshape(-1,2),axis=1)<.7)
                xy=moved.reshape(-1,2);px=np.rint(xy).astype(int);inside=(px[:,0]>=0)&(px[:,0]<960)&(px[:,1]>=0)&(px[:,1]<540)
                use&=inside
                for j in np.flatnonzero(use):use[j]=mask[px[j,1],px[j,0]]>0
                src=pts.reshape(-1,2)[use]*2;dst=xy[use]*2
                if len(src)>=12:
                    h,inliers=cv2.findHomography(src,dst,cv2.RANSAC,2.5)
                    if h is not None:
                        keep=inliers.ravel().astype(bool)
                        if keep.sum()>=12 and keep.mean()>.65 and cv2.contourArea(cv2.convexHull(dst[keep]))>14000:
                            transform=h
        transforms.append(transform)
    previous=gray;previous_mask=mask;previous_scene=row['scene']
cap.release()
# Propagate only along image-supported transforms, no more than 1 second from a direct match.
for order in [range(1,len(rows)),range(len(rows)-2,-1,-1)]:
    forward=isinstance(order,range) and order.step==1
    for i in order:
        if rows[i]['homography'] is not None:continue
        j=i-1 if forward else i+1;step=transforms[i] if forward else transforms[i+1]
        prev=rows[j]
        if step is None or prev['homography'] is None or rows[i]['scene']!=prev['scene']:continue
        age=prev.get('flow_age_s',0)+abs(rows[i]['t']-prev['t'])
        if age>1:continue
        h=np.array(prev['homography'])@(np.linalg.inv(step) if forward else step);h/=h[2,2]
        rows[i].update(homography=h.tolist(),status='floor_flow',flow_age_s=age,anchor_t=prev['anchor_t'],quality={'method':'floor_LK_RANSAC','maximum_age_s':1})
cap=cv2.VideoCapture(str(ROOT/'data/sample_6270_300.mp4'));cap.set(cv2.CAP_PROP_POS_MSEC,75000);cursor=3750
for i,(f,row) in enumerate(zip(raw,rows)):
    target=round(f['t']*50)
    while cursor<target:cap.grab();cursor+=1
    ok,im=cap.read();cursor+=1
    if not ok:raise RuntimeError(f['t'])
    row['keypoints']=[]
    if row['homography'] is not None:
        inv=np.linalg.inv(row['homography']);projected=project(list(LANDMARKS.values()),inv)
        seeds=[]
        for name,p in zip(LANDMARKS,projected):
            if not(25<p[0]<1895 and 440<p[1]<915):continue
            occluded=any(q['box'][0]-10<p[0]<q['box'][2]+10 and q['box'][1]-10<p[1]<q['box'][3]+10 for q in f['players'])
            if not occluded:seeds.append({'id':name,'image':p.tolist(),'court':LANDMARKS[name]})
        for p in refine_intersections(im,seeds):
            p['source']='line_intersection_detected' if p['source']=='line_intersection_detected' else 'registered_projection'
            row['keypoints'].append(p)
    if i%36==0 or i in [84,372,396,408,420,432,468]:
        if row['homography'] is not None:
            inv=np.linalg.inv(row['homography'])
            for line in court_lines():
                p=project(line,inv)
                if np.isfinite(p).all() and np.max(np.abs(p))<10000:cv2.polylines(im,[p.astype(np.int32)],False,(255,170,50),2,cv2.LINE_AA)
            for p in row['keypoints']:
                xy=tuple(map(int,p['image']));cv2.circle(im,xy,6,(0,220,255) if p['source']=='line_intersection_detected' else (255,170,50),-1)
        cv2.imwrite(str(OUT/f'final_calibration_{i:03}.jpg'),im)
    if i%120==0:print('Court flow/corner audit',i,flush=True)
cap.release();data['frames']=rows;data['valid_frames']=sum(r['homography'] is not None for r in rows);data['line_detection_count']=sum(p['source']=='line_intersection_detected' for r in rows for p in r['keypoints'])
(OUT/'court_map.json').write_text(json.dumps(data));print({k:data[k] for k in ['valid_frames','total_frames','line_detection_count']})
