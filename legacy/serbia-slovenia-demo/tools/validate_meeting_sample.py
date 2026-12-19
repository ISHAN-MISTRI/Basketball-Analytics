import json
from pathlib import Path
import cv2
from sample_logic import count_shots
ROOT=Path(__file__).resolve().parents[1]
summary=json.loads((ROOT/'output/meeting_sample.json').read_text())
cap=cv2.VideoCapture(str(ROOT/'output/michael_reviewed_sample.mp4'))
assert cap.isOpened(),'Sample video missing/unreadable'
fps=cap.get(cv2.CAP_PROP_FPS);n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
assert fps==25 and n==1025,(fps,n)
for seconds in (0,8,33,37,40):
    cap.set(cv2.CAP_PROP_POS_MSEC,seconds*1000);ok,frame=cap.read();assert ok and frame.shape==(960,1680,3)
cap.release()
totals=count_shots(summary['events'])
assert sum(p['fga'] for p in totals.values())==3
assert sum(p['fgm'] for p in totals.values())==2
assert sum(p['points'] for p in totals.values())==4
assert count_shots(summary['events'],until=82.9)=={}
assert sum(p['fga'] for p in count_shots(summary['events'],until=108).values())==2
assert len(summary['rendered_player_ids'])==6
for entry in summary['identity_sources']:
    for path in entry['evidence']:assert (ROOT/path).exists(),path
proposal_data=json.loads((ROOT/'output/shot_proposals.json').read_text())
report={'video_duration_s':n/fps,'resolution':[1680,960],'named_players':summary['rendered_player_ids'],'sample_attempts':3,'sample_makes':2,'sample_points':4,'automatic_proposals':len(proposal_data['proposals']),'automatic_counting_claim':False,'tests':['video frames decode','event totals reconcile','future events excluded','identity evidence exists','six reviewed player names rendered']}
(ROOT/'output/meeting_validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
