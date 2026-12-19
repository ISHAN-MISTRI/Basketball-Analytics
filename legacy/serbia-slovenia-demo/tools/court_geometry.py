"""Planar geometry and diagnostic drawing for the review-assisted court map."""
import cv2
import numpy as np

LANDMARKS={
 'left_far':[0,0],'left_near':[0,15],'right_far':[28,0],'right_near':[28,15],
 'mid_far':[14,0],'mid_near':[14,15],
 **{f'{side}_lane_{end}_{edge}':[x,y] for side,base,ft in [('left',0,5.8),('right',28,22.2)] for end,x in [('base',base),('ft',ft)] for edge,y in [('far',5.05),('near',9.95)]}
}

def project(points,h):
    return cv2.perspectiveTransform(np.asarray(points,dtype=np.float64).reshape(-1,1,2),np.asarray(h,dtype=np.float64)).reshape(-1,2)

def court_position(pixel,h):
    p=project([pixel],h)[0]
    return p.tolist() if np.isfinite(p).all() and 0<=p[0]<=28 and 0<=p[1]<=15 else None

def interpolate_calibration(current,following,t):
    if current['homography'] is None or following['homography'] is None or current['scene']!=following['scene'] or following['t']<=current['t']:
        return current
    alpha=float(np.clip((t-current['t'])/(following['t']-current['t']),0,1))
    pixels=np.array([[600,500],[1300,500],[1300,850],[600,850]],float)
    world=(1-alpha)*project(pixels,current['homography'])+alpha*project(pixels,following['homography'])
    h,_=cv2.findHomography(pixels,world,0)
    return {**current,'homography':h.tolist()} if h is not None else current

def court_lines():
    lines=[np.array([[0,0],[28,0],[28,15],[0,15],[0,0]]),np.array([[14,0],[14,15]])]
    angles=np.linspace(0,2*np.pi,100)
    lines.append(np.c_[14+1.8*np.cos(angles),7.5+1.8*np.sin(angles)])
    for left in [True,False]:
        x=0 if left else 28;ft=5.8 if left else 22.2;rim=1.575 if left else 26.425
        lines.append(np.array([[x,5.05],[ft,5.05],[ft,9.95],[x,9.95]]))
        lines.append(np.c_[ft+1.8*np.cos(angles),7.5+1.8*np.sin(angles)])
        lines.append(np.c_[rim+.22*np.cos(angles),7.5+.22*np.sin(angles)])
        # Three-point arc connected to the corner lines.
        a=np.arcsin(6.6/6.75);theta=np.linspace(-a,a,90)
        arc=np.c_[rim+(1 if left else -1)*6.75*np.cos(theta),7.5+6.75*np.sin(theta)]
        lines.append(np.vstack([[x,.9],arc,[x,14.1]]))
    return lines

def refine_intersections(image,points):
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,np.array([0,0,175]),np.array([179,85,255]));mask[:420]=0
    mask[920:]=0
    refined=[]
    for entry in points:
        seed=np.array(entry['image'],float);near=[]
        x,y=np.rint(seed).astype(int);x0=max(0,x-65);y0=max(0,y-65)
        roi=mask[y0:min(1080,y+66),x0:min(1920,x+66)]
        found=cv2.HoughLinesP(roi,1,np.pi/360,threshold=22,minLineLength=32,maxLineGap=12) if roi.size else None
        segments=[] if found is None else found[:60,0,:].astype(float)+[x0,y0,x0,y0]
        for seg in segments:
            a,b=seg[:2],seg[2:];v=b-a;u=np.dot(seed-a,v)/np.dot(v,v)
            distance=np.linalg.norm(seed-(a+np.clip(u,0,1)*v))
            if distance<40:near.append((a,b))
        options=[]
        for i,(a,b) in enumerate(near):
            for c,d in near[i+1:]:
                v=b-a;w=d-c;cross=np.cross(v,w)
                if abs(cross)/(np.linalg.norm(v)*np.linalg.norm(w))<.3:continue
                p=a+v*(np.cross(c-a,w)/cross);dist=np.linalg.norm(p-seed)
                if dist<22:options.append((dist,p))
        refined.append({**entry,'image':min(options,key=lambda q:q[0])[1].tolist() if options else entry['image'],'source':'line_intersection_detected' if options else 'reviewed_anchor'})
    return refined
