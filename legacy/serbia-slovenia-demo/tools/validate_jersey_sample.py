import csv,json
from pathlib import Path
import cv2
from jersey_identity import reviewed_identity
from sample_logic import count_shots
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/jersey_v5'
summary=json.loads((OUT/'meeting_sample.json').read_text());identities=json.loads((OUT/'identity_reviews.json').read_text());positions=json.loads((OUT/'mapped_positions.json').read_text())
assert len(summary['rendered_player_ids'])==10
for r in identities['reviews']:
    assert r['start_s']<r['end_s'] and len(r['evidence'])>=2
    for path in r['evidence']:assert (ROOT/path).exists(),path
for r in identities['nonplayer_exclusions']:assert (ROOT/r['evidence']).exists()
assert len(positions['frames'])==1025
def coverage(data):
    players=[p for f in data['frames'] for p in f['players']]
    named=[p for p in players if p['player_id']]
    return {'named_player_samples':len(named),'total_player_samples':len(players),'named_fraction':len(named)/len(players)}
before=coverage(json.loads((ROOT/'output/court_v4/mapped_positions.json').read_text()));after=coverage(positions)
assert after['named_player_samples']>before['named_player_samples']*1.5
for f in positions['frames']:
    named=[p['player_id'] for p in f['players'] if p['player_id']]
    assert len(named)==len(set(named)),f'Duplicate name at {f["t"]}'
    for p in f['players']:
        if p['player_id']:
            r=reviewed_identity(p['track'],f['t'],identities['reviews'])
            assert r is not None and r['player_id']==p['player_id'] and r['team']==p['team']
assert summary['identity_stats']['nonplayer_labels_removed']>0
totals=count_shots(summary['events']);assert [sum(p[k] for p in totals.values()) for k in ['fga','fgm','points']]==[3,2,4]
cap=cv2.VideoCapture(str(ROOT/'output/michael_jersey_names_sample.mp4'));assert cap.isOpened()
assert cap.get(cv2.CAP_PROP_FPS)==25 and cap.get(cv2.CAP_PROP_FRAME_COUNT)==1025
for s in [0,6,12,20,24,28,33,37,40]:
    cap.set(cv2.CAP_PROP_POS_MSEC,s*1000);ok,im=cap.read();assert ok and im.shape==(960,1680,3)
    if s==28:cv2.imwrite(str(OUT/'preview.jpg'),im)
cap.release()
report={'passed':True,'distinct_named_players':10,'named_player_ids':summary['rendered_player_ids'],'mapped_name_coverage_before':before,'mapped_name_coverage_after':after,'label_stats':summary['identity_stats'],'identity_intervals':len(identities['reviews']),'count_totals_unchanged':True,'automatic_identity_claim':False,'limitations':'Reviewed intervals with roster/reference help; raw OCR false positives are not accepted automatically. Coverage is not recognition accuracy. Unreviewed/crowded intervals remain track IDs.'}
(OUT/'validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
cards=[]
for pid in identities['named_player_ids']:
    entries=[r for r in identities['reviews'] if r['player_id']==pid];p=entries[0];images=list(dict.fromkeys(path for r in entries for path in r['evidence']))[:6]
    thumbs=''.join(f'<a href="../../{path}"><img src="../../{path}" alt="Original reviewed jersey view"></a>' for path in images)
    intervals=', '.join(f'T{r["track"]}: {r["start_s"]:.2f}–{r["end_s"]:.2f}s' for r in entries)
    note='This identity also uses the existing reference-assisted event review; the tiny #1 digit is less legible.' if pid=='SLO:1' else 'Original jersey views plus bounded track continuity; no global identity propagation.'
    cards.append(f'<article><h2>{p["team"]} #{p["jersey"]} {p["name"]}</h2><p>{intervals}</p>{thumbs}<p>{note}</p></article>')
(OUT/'identity_review.html').write_text('<!doctype html><meta charset="utf-8"><title>Reviewed jersey identities</title><style>body{background:#12202a;color:#dfebef;font:16px system-ui;max-width:1100px;margin:40px auto;padding:20px}img{height:190px;max-width:250px;object-fit:contain;margin:6px}article{border-top:1px solid #456;padding:20px 0}p{line-height:1.6}</style><h1>Ten player identities in reviewed intervals</h1><p>This sample is review-assisted. Names come from original jersey views, roster mapping and reference help where noted. OCR proposals are retained separately: tiny digit fragments and sponsor text produce false readings, so they do not assign names automatically. Track IDs may switch people during overlaps; names stop at the reviewed interval bounds. Unreviewed players keep track IDs. Name coverage is not measured identity accuracy.</p>'+''.join(cards),encoding='utf-8')
