"""Associate cached basketball detections at a denser, fixed sample cadence."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--timestamps', action='store_true')
parser.add_argument('--limit', type=int)
args = parser.parse_args()
meta = json.loads((ROOT / 'output/detection_cache.meta.json').read_text())
lines = (ROOT / 'output/detection_cache.jsonl').read_text().splitlines()
raw = [json.loads(line) for line in lines[:args.limit]]
tracker = ByteTrackTracker(frame_rate=meta['fps'],lost_track_buffer=60,track_activation_threshold=.40,high_conf_det_threshold=.40,minimum_iou_threshold=.08,minimum_consecutive_frames=2)
frames = []
counts = Counter()
last_mode=None
scene=0
for frame in raw:
    close=[p for p in frame['players'] if p['box'][3]-p['box'][1]>500 and p['box'][2]-p['box'][0]>300 and p['confidence']>.3]
    wide=[p for p in frame['players'] if 75<p['box'][3]-p['box'][1]<500 and p['box'][3]<970 and (p['box'][1]+p['box'][3])/2>350]
    mode='closeup' if close or (last_mode=='closeup' and len(wide)<3) else 'wide'
    if last_mode is not None and mode!=last_mode:
        tracker=ByteTrackTracker(frame_rate=meta['fps'],lost_track_buffer=60,track_activation_threshold=.40,high_conf_det_threshold=.40,minimum_iou_threshold=.08,minimum_consecutive_frames=2)
        scene+=1
    last_mode=mode
    good = close if mode=='closeup' else wide
    detections = sv.Detections(xyxy=np.array([p['box'] for p in good],dtype=np.float32).reshape(-1,4),confidence=np.array([p['confidence'] for p in good]),class_id=np.full(len(good),3))
    detections = detections.with_nms(threshold=.45,class_agnostic=True)
    tracked = tracker.update(detections,timestamp=frame['t'] if args.timestamps else None)
    result = []
    for box,tid,conf in zip(tracked.xyxy,tracked.tracker_id,tracked.confidence):
        if tid < 0:
            continue
        stable_id=scene*1000+int(tid)
        counts[stable_id] += 1
        result.append({'track':stable_id,'box':list(map(float,box)),'confidence':float(conf)})
    frames.append({'t':frame['t'],'scene':scene,'scene_mode':mode,'players':result,'ball':frame['ball'],'rim':frame['rim'],'jersey_numbers':frame['jersey_numbers']})
result = {'meta':meta,'frames':frames,'track_observations':dict(counts),'tracking':'ByteTrack - normalized player class','timing':'timestamps' if args.timestamps else 'fixed_cadence'}
suffix = 'timestamp' if args.timestamps else 'fixed'
(ROOT / f'output/tracks_{suffix}.json').write_text(json.dumps(result),encoding='utf-8')
print(json.dumps({'frames':len(frames),'unique_tracks':len(counts),'longest_track_seconds':[round(n/meta['fps'],2) for _,n in counts.most_common(12)]}))
