"""Fetch the client-supplied game for local processing; no browser cookies used."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'vendor'))
from yt_dlp import YoutubeDL
from yt_dlp.utils import download_range_func

parser = argparse.ArgumentParser()
parser.add_argument('--download', action='store_true')
parser.add_argument('--start', type=float)
parser.add_argument('--duration', type=float, default=300)
parser.add_argument('--height', type=int, default=1080)
args = parser.parse_args()
options = {
    'format': f'bestvideo[height<={args.height}][ext=mp4][vcodec^=avc1]+bestaudio[ext=m4a]/best[height<={args.height}]/best',
    'outtmpl': str(ROOT / 'data' / 'serbia_slovenia.%(ext)s'),
    'merge_output_format': 'mp4',
    'noplaylist': True,
    'socket_timeout': 20,
    'retries': 1,
    'quiet': True,
}
if args.start is not None:
    options['download_ranges'] = download_range_func(None, [(args.start, args.start + args.duration)])
    options['outtmpl'] = str(ROOT / 'data' / f'sample_{int(args.start)}_{int(args.duration)}.%(ext)s')
with YoutubeDL(options) as downloader:
    info = downloader.extract_info('https://www.youtube.com/watch?v=-HmkKIviuio', download=args.download)
    summary = {key: info.get(key) for key in ['id', 'title', 'duration', 'availability', 'width', 'height', 'chapters']}
    summary['formats'] = [{k: f.get(k) for k in ['format_id', 'width', 'height', 'ext', 'vcodec', 'acodec']} for f in info.get('formats', [])]
    (ROOT / 'data' / 'video_metadata.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k != 'formats'}, indent=2))
