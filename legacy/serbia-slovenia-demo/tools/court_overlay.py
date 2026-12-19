import cv2
import numpy as np
from court_geometry import court_lines,project,court_position

COLORS={'SRB':(245,190,110),'SLO':(150,235,130)}

def txt(im,s,x,y,scale=.4,color=(210,225,230)):
    cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)

def draw_court(im,x,y,w=350):
    scale=w/28;h=round(15*scale)
    cv2.rectangle(im,(x,y),(x+w,y+h),(46,63,68),-1)
    for line in court_lines():
        pts=np.rint(line*scale+[x,y]).astype(np.int32);cv2.polylines(im,[pts],False,(125,150,153),1,cv2.LINE_AA)
    return scale

def draw_live_map(canvas,row,players,x=1300,y=151):
    scale=draw_court(canvas,x,y);mapped=[]
    if row['homography'] is None:
        cv2.rectangle(canvas,(x+10,y+60),(x+340,y+113),(30,41,50),-1)
        txt(canvas,'Calibration unavailable',x+46,y+83,.5)
        txt(canvas,'Positions withheld',x+90,y+104)
        return mapped
    for p in players:
        xy=court_position(p['foot'],row['homography'])
        if xy is None:continue
        px,py=np.rint(np.array(xy)*scale+[x,y]).astype(int);color=COLORS.get(p['team'],(180,180,180))
        cv2.circle(canvas,(px,py),5,color,-1,cv2.LINE_AA);cv2.circle(canvas,(px,py),6,(20,27,32),1)
        # Compact labels explicitly distinguish roster jerseys from track IDs.
        txt(canvas,p['label'],min(x+325,px+7),max(y+10,py-5),.29,color)
        mapped.append({**p,'court_m_approx':xy})
    return mapped

def draw_paused_map(canvas,previous,age,x=1300,y=151):
    scale=draw_court(canvas,x,y)
    for p in previous:
        px,py=np.rint(np.array(p['court_m_approx'])*scale+[x,y]).astype(int)
        cv2.circle(canvas,(px,py),5,(135,145,150),1,cv2.LINE_AA)
    cv2.rectangle(canvas,(x+8,y+141),(x+342,y+179),(30,41,50),-1)
    txt(canvas,f'PAUSED - last wide view {age:.1f}s ago',x+15,y+158,.41)
    txt(canvas,'Ghost markers are not current positions',x+15,y+174,.36)

def draw_shot_map(canvas,shots,t,x=1300,y=732):
    scale=draw_court(canvas,x,y)
    grouped={}
    for i,s in enumerate(shots):
        if t<s['visible_after_s']:continue
        if 'court_m_approx' in s:
            center=np.rint(np.array(s['court_m_approx'])*scale+[x,y]).astype(int);color=COLORS[s['team']]
            cv2.circle(canvas,tuple(center),max(8,round(s['tolerance_radius_m']*scale)),color,1,cv2.LINE_AA)
            if s['outcome']=='made':cv2.circle(canvas,tuple(center),4,color,-1,cv2.LINE_AA)
            else:
                cv2.line(canvas,tuple(center-4),tuple(center+4),color,2);cv2.line(canvas,tuple(center+[-4,4]),tuple(center+[4,-4]),color,2)
            offset=[10,-12] if i!=2 else [14,22]
            label=center+offset
            cv2.line(canvas,tuple(center),tuple(label),color,1,cv2.LINE_AA)
            txt(canvas,str(i+1),int(label[0]),int(label[1]),.4,color)
            continue
        grouped.setdefault(s['zone'],[]).append((i,s))
    for entries in grouped.values():
        bounds=np.array(entries[0][1]['court_bounds_m']).reshape(2,2)*scale+[x,y];a,b=np.rint(bounds).astype(int)
        color=COLORS[entries[0][1]['team']];layer=canvas.copy();cv2.rectangle(layer,tuple(a),tuple(b),color,-1);cv2.addWeighted(layer,.22,canvas,.78,0,canvas)
        cv2.rectangle(canvas,tuple(a),tuple(b),color,2)
        # Event numbers label a region, not fabricated release-point coordinates.
        txt(canvas,'/'.join(str(i+1) for i,s in entries),int(a[0]+8),int((a[1]+b[1])/2+5),.48,color)

def draw_keypoints(image,row):
    for p in row['keypoints']:
        xy=tuple(np.rint(p['image']).astype(int))
        if p['source']=='line_intersection_detected':cv2.circle(image,xy,6,(0,220,255),2,cv2.LINE_AA)
        else:cv2.drawMarker(image,xy,(240,180,80),cv2.MARKER_CROSS,10,1)
