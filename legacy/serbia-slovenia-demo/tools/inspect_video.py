import argparse
import json
from pathlib import Path
import cv2
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--video', type=Path, default=root / 'data/sample_6270_300.mp4')
parser.add_argument('--start', type=int, default=0)
parser.add_argument('--step', type=int, default=15)
args = parser.parse_args()
capture = cv2.VideoCapture(str(args.video))
if not capture.isOpened():
    raise SystemExit(f'Could not open {args.video}')
metadata = {'file': args.video.name, 'fps': capture.get(cv2.CAP_PROP_FPS), 'frames': int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 'width': int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), 'height': int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))}
metadata['duration_seconds'] = metadata['frames'] / metadata['fps']
sheet = Image.new('RGB', (1920, 1240), '#111820')
draw = ImageDraw.Draw(sheet)
for index, seconds in enumerate(range(args.start, args.start + 12 * args.step, args.step)):
    capture.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
    ok, frame = capture.read()
    if not ok:
        continue
    picture = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    picture.thumbnail((480, 270))
    x, y = (index % 4) * 480, (index // 4) * 410
    sheet.paste(picture, (x, y + 30))
    draw.text((x + 10, y + 8), f'Excerpt {seconds}s', fill='white')
    if seconds in (30, 45, 60):
        cv2.imwrite(str(root / 'output' / f'raw_{seconds}s.jpg'), frame)
capture.release()
sheet.save(root / 'output' / f'contact_sheet_{args.start}_{args.step}.jpg')
(root / 'output/video_probe.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
print(json.dumps(metadata))
