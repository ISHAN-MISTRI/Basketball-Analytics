"""Publish manually reviewed full-glyph intervals on the current track IDs."""
import csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/jersey_v5'
roster={p['team']+':'+p['jersey']:p for p in csv.DictReader((ROOT/'data/official_players.csv').open())}
rows=[
 (0,'SLO:14',75.33,77.42,['track_0_75.33.jpg','track_0_76.50.jpg','track_0_77.42.jpg']),
 (1,'SLO:1',75.75,78.08,['track_1_75.75.jpg','track_1_78.08.jpg']),
 (2,'SRB:22',75.67,85.50,['track_2_75.67.jpg','track_2_79.58.jpg','track_2_85.50.jpg']),
 (3,'SRB:7',75.33,79.67,['track_3_75.33.jpg','track_3_79.67.jpg']),
 (4,'SRB:3',75.25,79.33,['track_4_75.25.jpg','track_4_77.00.jpg','track_4_79.33.jpg']),
 (5,'SRB:88',76.75,102.67,['track_5_76.75.jpg','track_5_81.92.jpg','track_5_87.08.jpg','track_5_97.50.jpg','track_5_102.67.jpg']),
 (6,'SLO:6',75,75.33,['track_6_75.00.jpg','track_6_75.33.jpg']),
 (7,'SLO:22',76,80,['dense_T7_76.00.jpg','dense_T7_79.00.jpg','dense_T7_80.00.jpg']),
 (7,'SLO:1',87,100,['dense_T7_90.00.jpg','dense_T7_97.00.jpg','dense_T7_98.00.jpg','dense_T7_99.00.jpg']),
 (10,'SLO:5',76,89,['dense_T10_76.00.jpg','dense_T10_81.00.jpg','dense_T10_86.00.jpg','dense_T10_89.00.jpg']),
 (10,'SLO:5',94,110,['dense_T10_94.00.jpg','dense_T10_100.00.jpg','dense_T10_101.00.jpg','dense_T10_108.00.jpg','dense_T10_110.00.jpg']),
 (11,'SRB:8',76.67,79.17,['track_11_76.67.jpg','track_11_77.67.jpg','track_11_79.17.jpg']),
 (12,'SLO:6',76.92,78.58,['track_12_76.92.jpg','track_12_77.92.jpg','track_12_78.58.jpg']),
 (14,'SRB:8',81.42,110.33,['track_14_81.42.jpg','track_14_87.00.jpg','track_14_98.33.jpg','track_14_103.92.jpg','track_14_109.50.jpg']),
 (16,'SLO:6',82,111,['dense_T16_82.00.jpg','dense_T16_88.00.jpg','dense_T16_94.00.jpg','dense_T16_103.00.jpg','dense_T16_110.00.jpg','dense_T16_111.00.jpg']),
 (17,'SRB:7',81.08,81.67,['track_17_81.08.jpg','track_17_81.33.jpg','track_17_81.67.jpg']),
 (19,'SRB:7',85.92,109.75,['track_19_85.92.jpg','track_19_95.42.jpg','track_19_100.25.jpg','track_19_105.00.jpg','track_19_109.75.jpg']),
 (20,'SLO:22',91,105,['dense_T20_91.00.jpg','dense_T20_93.00.jpg','dense_T20_100.00.jpg','dense_T20_103.00.jpg','dense_T20_105.00.jpg']),
 (21,'SRB:22',90.08,105.33,['track_21_90.08.jpg','track_21_97.33.jpg','track_21_100.92.jpg','track_21_104.58.jpg']),
 (24,'SLO:14',96,105,['dense_T24_96.00.jpg','dense_T24_97.00.jpg','dense_T24_101.00.jpg','dense_T24_104.00.jpg','dense_T24_105.00.jpg']),
 (25,'SRB:3',96.08,103.83,['track_25_96.08.jpg','track_25_101.25.jpg','track_25_103.83.jpg']),
 (28,'SRB:3',107.83,111.17,['track_28_107.83.jpg','track_28_109.08.jpg','track_28_111.17.jpg']),
 (1000,'SLO:22',111.58,112.92,['track_1000_111.58.jpg','track_1000_112.33.jpg','track_1000_112.83.jpg']),
 (2001,'SRB:7',114.75,115.75,['track_2001_114.75.jpg','track_2001_115.25.jpg','track_2001_115.75.jpg']),
 (2003,'SRB:22',113.17,115.75,['track_2003_113.17.jpg','track_2003_114.75.jpg','track_2003_115.75.jpg']),
 (2004,'SLO:1',113.17,114.17,['track_2004_113.17.jpg','track_2004_113.67.jpg','track_2004_114.17.jpg']),
 (2008,'SRB:8',113.17,115.92,['track_2008_113.17.jpg','track_2008_114.17.jpg','track_2008_115.75.jpg'])
]
reviews=[]
for track,pid,start,end,evidence in rows:
    p=roster[pid];files=['output/jersey_v5/'+file for file in evidence]
    for file in files:
        if not (ROOT/file).exists():raise ValueError(file)
    reviews.append({'track':track,'player_id':pid,'team':p['team'],'jersey':p['jersey'],'name':p['name'],'start_s':start,'end_s':end,'review_status':'approved','method':'visual_jersey_review_plus_bounded_track_continuity','evidence':files,'note':'Names are roster-linked and manually reviewed. Intervening overlap/team conflicts are withheld at render time. SLO #1 association also uses the existing reference-assisted event review; its tiny digit is less legible.' if pid=='SLO:1' else 'Approved only within these reviewed bounds; no cross-cut or global track identity propagation.'})
exclusions=[]
for track,start,end,file,reason in [(8,75,76.5,'track_8_75.00.jpg','bench coach'),(23,94.58,94.92,'track_23_94.75.jpg','referee'),(26,96.83,97.5,'track_26_97.25.jpg','referee'),(27,100.33,100.67,'track_27_100.50.jpg','bench coach'),(29,108.92,110.17,'track_29_109.25.jpg','referee'),(0,80.85,81,'dense_T0_81.00.jpg','track drift onto bench coach')]:
    path='output/jersey_v5/'+file
    if not (ROOT/path).exists():raise ValueError(path)
    exclusions.append({'track':track,'start_s':start,'end_s':end,'reason':reason,'evidence':path})
payload={'reviews':reviews,'nonplayer_exclusions':exclusions,'source':'manual review of original jersey views with roster mapping; OCR proposals retained separately and not automatically accepted','named_player_ids':sorted({r['player_id'] for r in reviews}),'limitations':'Review-assisted sample. Uncertain intervals remain local track IDs. Existing track switches and imperfect boxes are not solved by OCR.'}
(OUT/'identity_reviews.json').write_text(json.dumps(payload,indent=2));print({'players':payload['named_player_ids'],'intervals':len(reviews)})
