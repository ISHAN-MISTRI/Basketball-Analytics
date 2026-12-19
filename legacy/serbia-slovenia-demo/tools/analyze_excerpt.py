"""Auditable short-clip baseline. Does not invent shot outcomes or player totals."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
os.environ['USE_TF'] = '0'
os.environ['USE_TORCH'] = '1'
os.environ['HF_HOME'] = str(ROOT / 'models/huggingface')
os.environ['TORCH_HOME'] = str(ROOT / 'models/torch')
sys.modules['tensorflow'] = None
sys.path.insert(0, str(PROJECT / 'basketball-ai-v2/basketball_analytics/src'))

import cv2
import numpy as np
import torch
from trackers import ByteTrackTracker
from detector_backend import BasketballDetector, match_jerseys_to_players
from tracking.tracker import BasketballTracker, BallTracker

parser = argparse.ArgumentParser()
parser.add_argument('--video', type=Path, default=ROOT / 'data/sample_6270_300.mp4')
parser.add_argument('--start', type=float, default=75)
parser.add_argument('--duration', type=float, default=15)
parser.add_argument('--fps', type=float, default=5)
parser.add_argument('--ocr', action='store_true')
parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
args = parser.parse_args()
output = ROOT / 'output'
output.mkdir(exist_ok=True)
with (ROOT / 'data/official_players.csv').open(encoding='utf-8', newline='') as stream:
    roster = {(p['team'], p['jersey']): p['name'] for p in csv.DictReader(stream)}
print(f'Device: {args.device}; GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"}', flush=True)
detector = BasketballDetector(PROJECT / 'basketball-ai-v2/basketball_analytics/checkpoint_best_ema.pth', confidence_threshold=0.40, device=args.device)
if detector._backend != 'rfdetr':
    raise SystemExit('The trained basketball detector did not load. Refusing to silently substitute a generic detector.')
ocr = None
if args.ocr:
    import easyocr
    ocr = easyocr.Reader(['en'], gpu=False, model_storage_directory=str(ROOT / 'models/easyocr'), verbose=False)
def make_tracker():
    return ByteTrackTracker(frame_rate=args.fps, track_activation_threshold=.35, high_conf_det_threshold=.4, minimum_iou_threshold=.10, minimum_consecutive_frames=1, lost_track_buffer=15)
tracker = make_tracker()
ball_tracker = BallTracker(max_missed_frames=2)
team_votes = defaultdict(Counter)
number_votes = defaultdict(Counter)
last_candidate = {}
events = []
frames = []
colors = {'SLO': (150, 230, 100), 'SRB': (245, 180, 90), '?': (180, 180, 180)}

def team_from_crop(crop):
    if crop.size == 0:
        return '?'
    h, w = crop.shape[:2]
    torso = crop[int(h*.30):int(h*.55), int(w*.30):int(w*.70)]
    if torso.size == 0:
        return '?'
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    white = np.mean((hsv[:,:,1] < 85) & (hsv[:,:,2] > 155))
    dark = np.mean(hsv[:,:,2] < 100)
    if white > .30 and white > dark * 1.3:
        return 'SLO'
    if dark > .30 and dark > white * 1.3:
        return 'SRB'
    return '?'

capture = cv2.VideoCapture(str(args.video))
if not capture.isOpened():
    raise SystemExit(f'Cannot open {args.video}')
source_fps = capture.get(cv2.CAP_PROP_FPS)
width, height = int(capture.get(3)), int(capture.get(4))
writer = cv2.VideoWriter(str(output / 'baseline_annotated.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (1280, 820))
if not writer.isOpened():
    raise SystemExit('Cannot create annotated video')
processed = 0
start_clock = time.perf_counter()
previous_gray = None
segment = 0
try:
    for sample_index in range(int(args.duration * args.fps)):
        excerpt_s = args.start + sample_index / args.fps
        capture.set(cv2.CAP_PROP_POS_MSEC, excerpt_s * 1000)
        ok, image = capture.read()
        if not ok:
            break
        gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (64, 36))
        if previous_gray is not None and np.mean(cv2.absdiff(gray, previous_gray)) > 35:
            tracker = make_tracker()
            ball_tracker = BallTracker(max_missed_frames=2)
            team_votes.clear()
            number_votes.clear()
            segment += 1
        previous_gray = gray
        entities = detector.predict_all_entities(image)
        players = entities['players']
        keep = []
        for box in players.xyxy:
            x1,y1,x2,y2 = box
            keep.append((y2-y1) > height*.07 and y2 < height*.88 and (y1+y2)/2 > height*.34)
        players = players[np.array(keep, dtype=bool)].with_nms(threshold=.5, class_agnostic=True)
        # Player/action classes describe one person. Tracking them as separate
        # semantic classes fragments identities when the player's action changes.
        players.data['action_class'] = players.class_id.copy()
        players.class_id = np.full(len(players), 3, dtype=int)
        tracked = tracker.update(players, timestamp=excerpt_s)
        if tracked.tracker_id is not None:
            tracked = tracked[tracked.tracker_id >= 0]
        jerseys = match_jerseys_to_players(entities['jersey_numbers'], tracked)
        ball = ball_tracker.update(entities['ball'], sample_index)
        records = []
        for i, box in enumerate(tracked.xyxy):
            tid = int(tracked.tracker_id[i])
            x1,y1,x2,y2 = [int(v) for v in box]
            crop = image[max(0,y1):min(height,y2), max(0,x1):min(width,x2)]
            guess = team_from_crop(crop)
            if guess != '?':
                team_votes[tid][guess] += 1
            team = guess
            if ocr and tid in jerseys and sample_index % 5 == 0:
                jx1,jy1,jx2,jy2 = [int(v) for v in jerseys[tid]]
                jc = image[max(0,jy1):min(height,jy2),max(0,jx1):min(width,jx2)]
                if jc.size:
                    jc = cv2.resize(jc, None, fx=3, fy=3)
                    for _, text, confidence in ocr.readtext(jc, allowlist='0123456789', detail=1):
                        if confidence >= .65 and (team,text) in roster:
                            number_votes[(tid,team)][text] += 1
            jersey = None
            if number_votes[(tid,team)]:
                value, votes = number_votes[(tid,team)].most_common(1)[0]
                if votes >= 3 and votes / sum(number_votes[(tid,team)].values()) >= .75 and (team,value) in roster:
                    jersey = value
            name = roster.get((team,jersey)) if jersey else None
            track_key = f'{segment}:{tid}'
            label = f'{team} track {track_key}' if not name else f'{team} #{jersey} {name} [OCR - review]'
            color = colors[team]
            cv2.rectangle(image, (x1,y1), (x2,y2), color, 2)
            cv2.putText(image,label,(x1,max(25,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,.6,color,2,cv2.LINE_AA)
            action = int(tracked.data.get('action_class', tracked.class_id)[i])
            if action in (5,6) and sample_index-last_candidate.get(track_key,-1000) >= int(args.fps*4):
                events.append({'excerpt_time_s':round(excerpt_s,2),'track_key':track_key,'team_estimate':team,'jersey_estimate':jersey,'player_name_estimate':name,'type':'jump_shot_candidate' if action==5 else 'layup_dunk_candidate','outcome':None,'review_status':'unreviewed','source':'frame_action_detector'})
                last_candidate[track_key] = sample_index
            records.append({'track_key':track_key,'team_estimate':team,'jersey_estimate':jersey,'player_name_estimate':name,'box':[x1,y1,x2,y2],'action_class':action})
        handler = None
        if ball is not None:
            bx,by = map(float,ball)
            if 0 <= bx < width and 0 <= by < height:
                cv2.circle(image,(int(bx),int(by)),12,(0,215,255),3)
                nearby = [(np.hypot(bx-(p['box'][0]+p['box'][2])/2,by-(p['box'][1]+p['box'][3])/2),p) for p in records if p['box'][0]-20<=bx<=p['box'][2]+20 and p['box'][1]-20<=by<=p['box'][3]+20]
                if nearby:
                    handler = min(nearby,key=lambda pair:pair[0])[1]['track_key']
        frames.append({'excerpt_time_s':round(excerpt_s,2),'players':records,'ball_estimate':list(map(float,ball)) if ball is not None else None,'ball_status':'detected' if len(entities['ball']) else ('interpolated' if ball is not None else 'unknown'),'ball_handler_track_estimate':handler})
        view = cv2.resize(image,(1280,720))
        canvas = np.full((820,1280,3),(25,31,35),np.uint8)
        canvas[:720] = view
        cv2.putText(canvas,'SLOVENIA / SERBIA  |  AI BASELINE - UNREVIEWED',(20,750),cv2.FONT_HERSHEY_SIMPLEX,.65,(130,230,190),1,cv2.LINE_AA)
        cv2.putText(canvas,f'Excerpt {excerpt_s:.1f}s | Player tracks {len(records)} | Handler estimate: {handler or "unknown"}',(20,780),cv2.FONT_HERSHEY_SIMPLEX,.60,(235,235,235),1,cv2.LINE_AA)
        cv2.putText(canvas,'Track IDs are not jersey numbers. Shot candidates are not accepted attempts or outcomes.',(20,807),cv2.FONT_HERSHEY_SIMPLEX,.48,(190,190,190),1,cv2.LINE_AA)
        writer.write(canvas)
        if processed in (0,25,50):
            cv2.imwrite(str(output / f'baseline_frame_{processed}.jpg'),canvas)
        processed += 1
        if processed % 10 == 0:
            print(f'Processed {processed}/{int(args.duration*args.fps)} frames; {processed/(time.perf_counter()-start_clock):.2f} FPS',flush=True)
finally:
    capture.release()
    writer.release()
    result = {'status':'baseline_unreviewed','detector_backend':detector._backend,'source_video':args.video.name,'source_excerpt_start_requested_seconds':6270,'analyzed_excerpt_start_seconds':args.start,'sample_fps':args.fps,'frames_processed':processed,'runtime_seconds':round(time.perf_counter()-start_clock,2),'events':events,'frames':frames}
    (output / 'baseline_analysis.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(f'Saved {processed} frames and {len(events)} unreviewed action candidates.',flush=True)
