"""Validate rendering, mapping abstention and zone provenance; not positional accuracy."""
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from sample_logic import count_shots
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/court_v3'
cal=json.loads((OUT/'court_map.json').read_text());mapped=json.loads((OUT/'mapped_positions.json').read_text());summary=json.loads((OUT/'meeting_sample.json').read_text())
tracks=json.loads((ROOT/'output/continuity_v2/player_tracks_final.json').read_text())['frames']
assert len(cal['frames'])==492
assert cal['line_detection_count']>0
closeups=0
for f,tr in zip(cal['frames'],tracks):
    assert f['t']==tr['t'] and f['scene']==tr['scene']
    if tr['scene_mode']=='closeup':
        closeups+=1;assert f['homography'] is None
    if f['homography'] is not None:
        h=np.array(f['homography']);assert np.isfinite(h).all() and abs(np.linalg.det(h))>1e-12
    if f['status']=='floor_flow':assert f['flow_age_s']<=1
    assert all(p['source'] in ('line_intersection_detected','registered_projection') for p in f['keypoints'])
assert closeups>0
assert len(mapped['frames'])==1025
for f in mapped['frames']:
    if f['calibration_status']=='unavailable':assert f['players']==[]
    for p in f['players']:
        x,y=p['court_m_approx'];assert 0<=x<=28 and 0<=y<=15
shots=mapped['shot_locations'];assert shots['coordinate_precision']=='zone_only'
assert {s['event_id'] for s in shots['shots']}=={s['id'] for s in summary['events']}
for s in shots['shots']:
    assert (ROOT/s['evidence']).exists()
    assert 'court_m_approx' not in s,'Zone-only source must not invent a point'
    a,b,c,d=s['court_bounds_m'];assert 0<=a<c<=28 and 0<=b<d<=15
totals=count_shots(summary['events']);assert [sum(p[k] for p in totals.values()) for k in ['fga','fgm','points']]==[3,2,4]
assert len(list(csv.DictReader((OUT/'player_positions.csv').open())))==sum(len(f['players']) for f in mapped['frames'])
cap=cv2.VideoCapture(str(ROOT/'output/michael_court_map_sample.mp4'));assert cap.isOpened()
assert cap.get(cv2.CAP_PROP_FPS)==25 and cap.get(cv2.CAP_PROP_FRAME_COUNT)==1025
for seconds in [0,6,12,20,28,33,37,40]:
    cap.set(cv2.CAP_PROP_POS_MSEC,seconds*1000);ok,im=cap.read();assert ok and im.shape==(960,1680,3)
    if seconds==40:cv2.imwrite(str(OUT/'preview.jpg'),im)
cap.release()
report={'passed':True,'duration_s':41,'valid_calibration_frames':cal['valid_frames'],'analysis_frames':492,'line_intersection_observations':cal['line_detection_count'],'mapped_player_samples':sum(len(f['players']) for f in mapped['frames']),'shot_locations':'3 reviewed paint zones, no exact release coordinates','reviewed_totals':{'attempts':3,'makes':2,'points':4},'limitations':'Reviewed anchors plus automatic floor registration. Structural tests and sampled visual alignment; no measured meter-level or landmark accuracy.'}
(OUT/'validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
