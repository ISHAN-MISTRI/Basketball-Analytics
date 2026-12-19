import json
from pathlib import Path
import cv2
ROOT=Path(__file__).resolve().parents[1]
data=json.loads((ROOT/'output/tracks_fixed.json').read_text())
cap=cv2.VideoCapture(str(ROOT/'data/sample_6270_300.mp4'))
for seconds in [76,80,81.5,84,100,106,108,109.5,112]:
    frame=min(data['frames'],key=lambda f:abs(f['t']-seconds))
    cap.set(cv2.CAP_PROP_POS_MSEC,frame['t']*1000);ok,image=cap.read()
    if not ok:continue
    for player in frame['players']:
        x1,y1,x2,y2=map(int,player['box'])
        cv2.rectangle(image,(x1,y1),(x2,y2),(0,220,255),2)
        cv2.putText(image,str(player['track']),(x1,y1-8),cv2.FONT_HERSHEY_SIMPLEX,.9,(0,220,255),2)
    cv2.imwrite(str(ROOT/'output'/f'track_review_{seconds}.jpg'),image)
cap.release()
