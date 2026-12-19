import cv2
import numpy as np

def wood_boundary(image):
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,np.array([8,25,65]),np.array([35,235,255])).astype(np.float32)/255
    support=cv2.boxFilter(mask,-1,(121,19))
    support[:220]=0
    boundary=np.full(image.shape[1],1080.,dtype=float)
    for x in range(image.shape[1]):
        valid=np.flatnonzero(support[:,x]>.55)
        if len(valid):boundary[x]=valid[0]
    return boundary

def on_court(box,boundary):
    x1,y1,x2,y2=box;x=int(np.clip((x1+x2)/2,0,len(boundary)-1))
    return y2>=boundary[x]-15

def team_color(image,box):
    x1,y1,x2,y2=map(int,box);h=y2-y1;w=x2-x1
    crop=image[max(0,y1+int(h*.22)):min(image.shape[0],y1+int(h*.58)),max(0,x1+int(w*.25)):min(image.shape[1],x1+int(w*.75))]
    if not crop.size:return None
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    light=np.mean((hsv[:,:,1]<85)&(hsv[:,:,2]>145));dark=np.mean(hsv[:,:,2]<115)
    if light>.38 and light>dark*1.5:return 'SLO'
    if dark>.36 and dark>light*1.4:return 'SRB'
    return None

def ball_appearance(image,point,orange_threshold=.14):
    x,y=np.rint(point).astype(int);r=9
    if x-r<0 or y-r<0 or x+r>=image.shape[1] or y+r>=image.shape[0]:return False
    patch=image[y-r:y+r+1,x-r:x+r+1];hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
    orange=np.mean((hsv[:,:,0]<25)&(hsv[:,:,1]>105)&(hsv[:,:,2]>45)&(hsv[:,:,2]<245))
    contrast=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY).std()
    return bool(orange>orange_threshold and contrast>15)
