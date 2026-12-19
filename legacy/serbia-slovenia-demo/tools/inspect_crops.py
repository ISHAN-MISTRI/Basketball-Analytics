import json
import cv2
from PIL import Image, ImageDraw
from pathlib import Path
root = Path(__file__).resolve().parents[1]
d = json.loads((root / 'output/baseline_analysis.json').read_text())
f = d['frames'][25]
c = cv2.VideoCapture(str(root / 'data/sample_6270_300.mp4'))
c.set(cv2.CAP_PROP_POS_MSEC, f['excerpt_time_s'] * 1000)
ok, image = c.read()
sheet = Image.new('RGB', (1000, 600))
draw = ImageDraw.Draw(sheet)
for index, player in enumerate(f['players']):
    x1,y1,x2,y2 = player['box']
    crop = Image.fromarray(cv2.cvtColor(image[y1:y2,x1:x2], cv2.COLOR_BGR2RGB))
    crop.thumbnail((150,240))
    x,y = (index%5)*200, (index//5)*300
    sheet.paste(crop,(x,y+25))
    draw.text((x,y),player['track_key']+' '+player['team_estimate'],fill='white')
sheet.save(root / 'output/player_crops.jpg')
