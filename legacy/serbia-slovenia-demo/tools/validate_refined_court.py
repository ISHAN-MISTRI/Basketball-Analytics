"""Check improved mapping coverage, explicit pauses and shot-point provenance."""
import csv,json
from pathlib import Path
import cv2
import numpy as np
from court_geometry import project
from sample_logic import count_shots
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/court_v4'
cal=json.loads((OUT/'court_map.json').read_text());positions=json.loads((OUT/'mapped_positions.json').read_text());shots=json.loads((OUT/'shot_locations.json').read_text());summary=json.loads((OUT/'meeting_sample.json').read_text())
assert cal['valid_frames']>422 and len(cal['frames'])==492
for f in cal['frames']:
    if f['status']=='bracketed_camera_interpolation':
        q=f['quality'];assert q['end_s']-q['start_s']<=.75
        endpoints=[r for r in cal['frames'] if r['t'] in [q['start_s'],q['end_s']]];assert len(endpoints)==2 and all(r['scene']==f['scene'] for r in endpoints)
    assert f.get('smoothing_max_adjustment_m',0)<=.2
assert len(positions['frames'])==1025
paused=0
for f in positions['frames']:
    if f['paused_snapshot_time_s'] is not None:
        paused+=1;assert f['players']==[] and f['paused_snapshot_time_s']<f['t']
    if f['calibration_status']=='unavailable':assert f['players']==[]
    for p in f['players']:
        x,y=p['court_m_approx'];assert 0<=x<=28 and 0<=y<=15
assert paused>0
assert len(shots['shots'])==3
for s in shots['shots']:
    assert s['automatic_location'] is False and (ROOT/s['evidence']).exists()
    assert .5<=s['tolerance_radius_m']<=2
    frame=min(cal['frames'],key=lambda r:abs(r['t']-s['contact_time_s']))
    np.testing.assert_allclose(project([s['floor_pixel']],frame['homography'])[0],s['court_m_approx'])
    x,y=s['court_m_approx'];assert 0<=x<=28 and 0<=y<=15
    assert (x>22 if s['team']=='SRB' else x<6)
assert len(list(csv.DictReader((OUT/'shot_locations.csv').open())))==3
totals=count_shots(summary['events']);assert [sum(p[k] for p in totals.values()) for k in ['fga','fgm','points']]==[3,2,4]
cap=cv2.VideoCapture(str(ROOT/'output/michael_refined_court_sample.mp4'));assert cap.isOpened()
assert cap.get(cv2.CAP_PROP_FPS)==25 and cap.get(cv2.CAP_PROP_FRAME_COUNT)==1025
for s in [0,6,9,21,24,28,33,37,40]:
    cap.set(cv2.CAP_PROP_POS_MSEC,s*1000);ok,im=cap.read();assert ok and im.shape==(960,1680,3)
    if s==40:cv2.imwrite(str(OUT/'preview.jpg'),im)
cap.release()
report={'passed':True,'calibration_before':422,'calibration_after':cal['valid_frames'],'total_analysis_frames':492,'paused_render_frames':paused,'held_out_pixel_alignment_checks':cal['held_out_checks'],'shot_locations':'3 manually reviewed support-point estimates, not exact release coordinates','tolerance_radii_m':[s['tolerance_radius_m'] for s in shots['shots']],'selected_counts':{'attempts':3,'makes':2,'points':4},'limitations':'Coverage is not accuracy. Three approximate circle-centre checks are not a general calibration benchmark. Rings are review tolerances, not calibrated confidence intervals.'}
(OUT/'validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
