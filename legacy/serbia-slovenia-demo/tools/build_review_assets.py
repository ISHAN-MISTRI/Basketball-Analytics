"""Create playable evidence clips and a factual report draft from reviewed references."""
import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
events = json.loads((root / 'data/reviewed_events.json').read_text(encoding='utf-8'))
for event in {event['clip_file']:event for event in events}.values():
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-ss',str(event['clip_start_s']),'-i',str(root / 'data/sample_6270_300.mp4'),'-t',str(event['clip_end_s']-event['clip_start_s']),'-vf','scale=1280:-2','-c:v','libx264','-preset','fast','-crf','23','-an','-movflags','+faststart',str(root / event['clip_file'])],check=True)
report = '''# Sample scouting evidence: Serbia–Slovenia

Working sample for Michael. Selected possessions only; this is not a complete game evaluation.

## Andrej Lucic, Serbia #7

**Official full-game statistics:** 5 points, 2/10 field goals, 1/4 three-pointers, 1 rebound and 4 turnovers in 20:21. These numbers are imported from FIBA, not calculated by our model.

**Position offense — selected possession:** At Q4 09:36, the official record credits Lucic with a made two-point driving layup. The matching video sequence shows the drive, finish and transition, with Serbia's score moving from 46 to 48. See `lucic_driving_layup.mp4`.

**Shooting:** This possession supplies a finishing example. His overall shooting totals require broader film review before explaining shot quality or reasons for misses.

**Body/athleticism, defense/rebounding, miscellaneous and overall rating:** Scout assessment pending. This sample does not establish a professional projection.

## Filip Petkovski, Slovenia #22

**Official full-game statistics:** 13 points, 4/9 field goals, 3/7 three-pointers, 5 rebounds, 7 assists and 3 steals in 21:02. Imported from FIBA.

**Position offense / rebounding — selected possession:** The official play-by-play records an offensive rebound at Q4 09:09 and a made layup at 09:08. The linked video shows the initial Slovenia attempt, rebound contest and follow-up finish. See `slovenia_second_chance.mp4`.

**Overall rating:** Scout assessment pending. A single possession is supporting evidence rather than a complete evaluation.

## Provenance and limits

Player attribution and game clocks in these examples use the official play-by-play, checked against sampled video sequences. They are reference-assisted reviews, not independent automatic identity/event detections. Excerpt timestamps are approximate. The separate AI baseline must remain labeled unreviewed until checked. Full-game official statistics must remain separate from selected video events.

Source: https://www.fiba.basketball/en/events/fiba-u20-eurobasket-2026/games/131751-SLO-SRB#boxscore
'''
(root / 'output/sample_scouting_draft.md').write_text(report,encoding='utf-8')
print('Created two evidence clips and a reference-assisted scouting draft.')
