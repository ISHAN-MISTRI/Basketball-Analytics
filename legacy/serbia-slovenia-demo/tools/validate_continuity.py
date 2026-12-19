"""Check continuity bounds and sample provenance, without claiming model accuracy."""
import json
from pathlib import Path
import cv2
from sample_logic import count_shots
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/continuity_v2'
summary=json.loads((OUT/'meeting_sample.json').read_text())
balls=json.loads((OUT/'ball_path.json').read_text())
tracks=json.loads((OUT/'player_tracks_final.json').read_text())
assert len(balls['frames'])==len(tracks['frames'])==492
for b,p in zip(balls['frames'],tracks['frames']):
    assert b['t']==p['t'] and b['scene']==p['scene']
    assert (b['point'] is None)==(b['status']=='unknown')
    if b['point'] is not None:assert 0<=b['point'][0]<1920 and 0<=b['point'][1]<1080
    if b['status']=='predicted':assert b['evidence']['gap_s']<=.17
    if b['status']=='interpolated':
        e=b['evidence'];assert e['bracket_end_s']-e['bracket_start_s']<=1/3+.00002
        assert e['bracket_start_s']<b['t']<e['bracket_end_s']
        endpoints=[f for f in balls['frames'] if f['t'] in (e['bracket_start_s'],e['bracket_end_s'])]
        assert len(endpoints)==2 and all(f['scene']==b['scene'] for f in endpoints)
    assert len({q['track'] for q in p['players']})==len(p['players'])
    for q in p['players']:
        a,c,d,e=q['box'];assert d>a and e>c
assert summary['team_track_frames']['SLO']>1000 and summary['team_track_frames']['SRB']>1000
assert len(summary['rendered_player_ids'])==7
assert summary['ball_status_counts']==balls['counts']
totals=count_shots(summary['events'])
assert [sum(p[k] for p in totals.values()) for k in ('fga','fgm','points')]==[3,2,4]
assert summary['automatic_counts'] is False
cap=cv2.VideoCapture(str(ROOT/'output/michael_continuity_sample.mp4'))
assert cap.isOpened()
fps=cap.get(cv2.CAP_PROP_FPS);n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
assert fps==25 and n==1025
for seconds in [0,6,12,20,28,33,37,40]:
    cap.set(cv2.CAP_PROP_POS_MSEC,seconds*1000);ok,img=cap.read();assert ok and img.shape==(960,1680,3)
cap.release()
report={'passed':True,'duration_s':n/fps,'named_players':summary['rendered_player_ids'],'team_track_frames':summary['team_track_frames'],'ball_status_counts':balls['counts'],'sample_totals':{'attempts':3,'makes':2,'points':4},'limitations':'Structural checks and sampled visual review; no measured identity or ball accuracy claim. Counts are reviewed.'}
(OUT/'validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
