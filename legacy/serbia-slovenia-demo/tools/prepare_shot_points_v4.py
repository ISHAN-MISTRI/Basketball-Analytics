import csv,json
from pathlib import Path
import cv2
import numpy as np
from court_geometry import project,court_position
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/court_v4'
reviews=json.loads((ROOT/'data/shot_location_reviews_v4.json').read_text());court=json.loads((OUT/'court_map.json').read_text());shots=[]
for r in reviews['reviews']:
    frame=min(court['frames'],key=lambda f:abs(f['t']-r['contact_time_s']))
    if frame['homography'] is None:raise ValueError(f'No calibration for {r["event_id"]}')
    xy=court_position(r['floor_pixel'],frame['homography'])
    if xy is None:raise ValueError('Reviewed shot floor point maps outside court')
    px=np.array(r['floor_pixel']);d=r['pixel_tolerance']
    samples=project([px+[a*d,b*d] for a in [-1,0,1] for b in [-1,0,1]],frame['homography'])
    radius=max(r['minimum_tolerance_m'],float(np.max(np.linalg.norm(samples-xy,axis=1))))
    shot={**r,'court_m_approx':xy,'tolerance_radius_m':radius,'calibration_time_s':frame['t'],'calibration_status':frame['status'],'location_source':'reviewed_support_point_projected_to_floor','automatic_location':False}
    shots.append(shot)
    im=cv2.imread(str(ROOT/r['evidence']));point=tuple(map(int,r['floor_pixel']));cv2.circle(im,point,12,(0,220,255),2);cv2.rectangle(im,tuple(px-d),tuple(px+d),(0,220,255),1)
    cv2.putText(im,f'{r["event_id"]}: reviewed support point, not ball release',(30,55),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,220,255),2)
    cv2.imwrite(str(OUT/f'{r["event_id"]}_location_evidence.jpg'),im)
payload={'coordinate_precision':'reviewed_takeoff_estimate','method':reviews['method'],'uncertainty_note':reviews['uncertainty_note'],'shots':shots,'count_scope':'Three selected reference-assisted events. Not an exhaustive audit of every contested attempt/touch.'}
(OUT/'shot_locations.json').write_text(json.dumps(payload,indent=2));print(json.dumps([{'event':s['event_id'],'court_m_approx':s['court_m_approx'],'tolerance_radius_m':s['tolerance_radius_m']} for s in shots]))
with (OUT/'shot_locations.csv').open('w',newline='') as stream:
    writer=csv.writer(stream);writer.writerow(['event_id','reference_player_id','outcome','support_time_s','release_window_start_s','release_window_end_s','x_m_estimate','y_m_estimate','review_tolerance_radius_m','automatic_location'])
    for s in shots:writer.writerow([s['event_id'],s['player_id'],s['outcome'],s['contact_time_s'],*s['release_window_s'],*s['court_m_approx'],s['tolerance_radius_m'],False])
cards=''.join(f'<article><h2>{s["player_id"]} · {s["outcome"]}</h2><p>Floor contact at {s["contact_time_s"]:.1f}s; estimated position ({s["court_m_approx"][0]:.1f}, {s["court_m_approx"][1]:.1f}) m. Review tolerance: {s["tolerance_radius_m"]:.1f} m.</p><img src="{s["event_id"]}_location_evidence.jpg" alt="Reviewed floor support point"><p>{s["note"]}</p></article>' for s in shots)
(OUT/'location_review.html').write_text('<!doctype html><meta charset="utf-8"><title>Shot location evidence</title><style>body{background:#111e27;color:#e0e9ef;font:16px system-ui;max-width:1100px;margin:40px auto;padding:20px}img{width:100%}article{margin:35px 0}p{line-height:1.6}</style><h1>Reviewed shot-location estimates</h1><p>Yellow marks show the selected floor support point and pixel tolerance. The chart uses takeoff estimates, not the airborne ball. Player attribution remains reference-assisted; rings are review tolerances, not measured confidence intervals. These are three selected events, not an exhaustive count of every attempt or contested touch.</p>'+cards,encoding='utf-8')
