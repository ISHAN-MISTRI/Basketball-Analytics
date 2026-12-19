"""Persist detector evidence once, so tracking/OCR can be iterated independently."""
import argparse
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ['USE_TF'] = '0'
os.environ['USE_TORCH'] = '1'
os.environ['HF_HOME'] = str(ROOT / 'models/huggingface')
os.environ['TORCH_HOME'] = str(ROOT / 'models/torch')
import cv2
import torch
from detector_backend import BasketballDetector

parser = argparse.ArgumentParser()
parser.add_argument('--start', type=float, default=75)
parser.add_argument('--end', type=float, default=116)
parser.add_argument('--fps', type=float, default=12)
args = parser.parse_args()
path = ROOT / 'output/detection_cache.jsonl'
meta = {'start':args.start,'end':args.end,'fps':args.fps,'threshold':.25,'source':'sample_6270_300.mp4','backend':'RFDETRSmall','weights':'checkpoint_best_ema.pth'}
meta_path = path.with_suffix('.meta.json')
existing = 0
if path.exists():
    if json.loads(meta_path.read_text()) != meta:
        raise SystemExit('Existing cache has different settings; choose a separate output before replacing it.')
    existing = len(path.read_text().splitlines())
meta_path.write_text(json.dumps(meta,indent=2))
model = BasketballDetector(ROOT.parent / 'basketball-ai-v2/basketball_analytics/checkpoint_best_ema.pth', confidence_threshold=.25, device='cuda' if torch.cuda.is_available() else 'cpu')
capture = cv2.VideoCapture(str(ROOT / 'data/sample_6270_300.mp4'))
capture.set(cv2.CAP_PROP_POS_MSEC, args.start*1000)
source_fps = capture.get(cv2.CAP_PROP_FPS)
begin = time.perf_counter()
with path.open('a',encoding='utf-8') as stream:
    for index in range(existing, round((args.end-args.start)*args.fps)):
        seconds = args.start + index/args.fps
        capture.set(cv2.CAP_PROP_POS_MSEC, seconds*1000)
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f'Cannot read frame at {seconds}')
        result = model.predict_all_entities(frame)
        record = {'index':index,'t':round(seconds,5)}
        for name, detections in result.items():
            record[name] = [{'box':list(map(float,b)), 'confidence':float(c), 'class_id':int(k)} for b,c,k in zip(detections.xyxy,detections.confidence,detections.class_id)]
        stream.write(json.dumps(record)+'\n')
        stream.flush()
        if (index+1)%24 == 0:
            print(f'Cached {index+1}/{round((args.end-args.start)*args.fps)} frames, {(index+1-existing)/(time.perf_counter()-begin):.2f} FPS',flush=True)
capture.release()
print(f'Cache ready: {path}',flush=True)
