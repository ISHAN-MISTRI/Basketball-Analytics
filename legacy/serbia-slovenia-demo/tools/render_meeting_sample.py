"""Render reviewed names/counts and machine ball evidence with visible provenance."""
import bisect
import argparse
import csv
import json
from pathlib import Path
import subprocess
import cv2
import numpy as np
from sample_logic import count_shots,identity_at
from continuity_common import team_color,on_court
from court_overlay import draw_live_map,draw_shot_map,draw_keypoints,draw_paused_map
from court_geometry import interpolate_calibration
from jersey_identity import reviewed_identity,excluded_track,resolve_duplicate_identities
cv2.setNumThreads(2)
parser=argparse.ArgumentParser();parser.add_argument('--continuity-v2',action='store_true');parser.add_argument('--court-map',action='store_true');parser.add_argument('--court-refined',action='store_true');parser.add_argument('--jersey-refined',action='store_true');args=parser.parse_args();jerseys=args.jersey_refined;refined=args.court_refined or jerseys;court=args.court_map or refined;v2=args.continuity_v2 or court
ROOT=Path(__file__).resolve().parents[1]
tracks=json.loads((ROOT/('output/continuity_v2/player_tracks_final.json' if v2 else 'output/tracks_fixed.json')).read_text())
ball_data=json.loads((ROOT/'output/continuity_v2/ball_path.json').read_text()) if v2 else None
court_dir='court_v4' if refined else 'court_v3'
output_dir='jersey_v5' if jerseys else court_dir
jersey_reviews=json.loads((ROOT/'output/jersey_v5/identity_reviews.json').read_text()) if jerseys else None
court_data=json.loads((ROOT/'output'/court_dir/'court_map.json').read_text()) if court else None
shot_locations=json.loads((ROOT/'output/court_v4/shot_locations.json' if refined else ROOT/'data/shot_locations.json').read_text()) if court else None
decisions=json.loads((ROOT/'data/identity_reviews.json').read_text())
reviewed=json.loads((ROOT/'data/reviewed_events.json').read_text())
events=[{'id':e['id'],'player_id':e['player_id'],'name':e['player_name'],'time_s':e['excerpt_time_s_approx'],'shot_value':2,'outcome':e['outcome'],'game_clock':e['game_clock'],'review_status':'approved','source':'video_review_plus_official_play_by_play','automatic':False} for e in reviewed]
roster={p['team']+':'+p['jersey']:p for p in csv.DictReader((ROOT/'data/official_players.csv').open())}
for decision in decisions:
    if decision['player_id'] not in roster:raise ValueError('Unknown reviewed identity')
    for path in decision['evidence']:
        if not (ROOT/path).exists():raise ValueError(f'Missing evidence {path}')
frames=tracks['frames'];times=[f['t'] for f in frames]
start,end=75.,116.;fps=25
destination=ROOT/'output'/('michael_jersey_names_sample.mp4' if jerseys else 'michael_refined_court_sample.mp4' if refined else 'michael_court_map_sample.mp4' if court else 'michael_continuity_sample.mp4' if v2 else 'michael_reviewed_sample.mp4')
encoder=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','bgr24','-s','1680x960','-r',str(fps),'-i','pipe:0','-c:v','libx264','-preset','fast','-crf','21','-pix_fmt','yuv420p','-an','-movflags','+faststart',str(destination)],stdin=subprocess.PIPE)
capture=cv2.VideoCapture(str(ROOT/'data/sample_6270_300.mp4'))
capture.set(cv2.CAP_PROP_POS_MSEC,start*1000)
colors={'SRB':(245,190,110),'SLO':(150,235,130)}

def text(canvas,s,x,y,size=.55,color=(228,235,239),thickness=1):
    cv2.putText(canvas,str(s),(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,thickness,cv2.LINE_AA)

def current_color(image,box):
    x1,y1,x2,y2=map(int,box);h=y2-y1;w=x2-x1
    crop=image[max(0,y1+int(h*.25)):y1+int(h*.55),max(0,x1+int(w*.3)):x1+int(w*.7)]
    if crop.size==0:return None
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    white=np.mean((hsv[:,:,1]<70)&(hsv[:,:,2]>155));dark=np.mean(hsv[:,:,2]<110)
    if white>.6 and dark<.15:return 'SLO'
    if dark>.6 and white<.15:return 'SRB'
    return None

rendered_names=set();suppressed=0;live_team_cache={};team_track_frames={'SLO':0,'SRB':0,'unknown':0};drawn_counts=[]
map_records=[];last_mapped=[];last_mapped_t=None
identity_stats={'named_player_frames':0,'unnamed_player_frames':0,'nonplayer_labels_removed':0}
try:
    for index in range(round((end-start)*fps)):
        t=start+index/fps
        # Source is 50 FPS. Read sequentially to preserve normal-speed motion.
        ok,image=capture.read()
        if not ok:raise RuntimeError('Video ended unexpectedly')
        capture.grab()
        clean_image=image.copy()
        fi=max(0,bisect.bisect_right(times,t)-1);frame=frames[fi]
        next_frame=frames[min(fi+1,len(frames)-1)]
        next_players={p['track']:p for p in next_frame['players']} if next_frame['scene']==frame['scene'] else {}
        visible=[];map_players=[]
        frame_team_counts={'SLO':0,'SRB':0,'unknown':0};label_rectangles=[]
        resolved=resolve_duplicate_identities({p['track']:reviewed_identity(p['track'],t,jersey_reviews['reviews']) for p in frame['players'] if not excluded_track(p['track'],t,jersey_reviews['nonplayer_exclusions'])}) if jerseys else {}
        if v2:
            edge_samples=ball_data['frames'][fi]['court_boundary_samples']
            boundary=np.interp(np.arange(1920),np.arange(len(edge_samples))*40,edge_samples)
        for player in frame['players']:
            if jerseys and excluded_track(player['track'],t,jersey_reviews['nonplayer_exclusions']):
                identity_stats['nonplayer_labels_removed']+=1;continue
            box=np.array(player['box'])
            if player['track'] in next_players and next_frame['t']>frame['t']:
                alpha=np.clip((t-frame['t'])/(next_frame['t']-frame['t']),0,1)
                box=(1-alpha)*box+alpha*np.array(next_players[player['track']]['box'])
            decision=identity_at(player['track'],t,decisions) if not v2 else None
            if v2:
                if frame['scene_mode']!='closeup' and not on_court(box,boundary):continue
                if jerseys:decision=resolved.get(player['track'])
                else:
                    identity=tracks['identities'].get(str(player['track']))
                    if identity and identity['start_s']<=t<=identity['end_s']:
                        p=roster[identity['player_id']];decision={'player_id':identity['player_id'],'name':p['name'],'jersey':p['jersey'],'team':p['team']}
            if decision is None and not v2:continue
            color_guess=current_color(clean_image,box)
            if decision and color_guess and color_guess!=decision['team']:
                suppressed+=1
                if not v2:continue
                decision=None
            display_team=decision['team'] if decision else None
            if v2:
                observation=team_color(clean_image,box)
                if observation:live_team_cache[player['track']]=(observation,t)
                if not display_team:
                    cached=live_team_cache.get(player['track'])
                    display_team=observation or (cached[0] if cached and t-cached[1]<.4 else None)
            if decision:
                visible.append(decision['player_id']);rendered_names.add(decision['player_id'])
            identity_stats['named_player_frames' if decision else 'unnamed_player_frames']+=1
            frame_team_counts[display_team or 'unknown']+=1
            team_track_frames[display_team or 'unknown']+=1
            x1,y1,x2,y2=box*(2/3)
            # Paint on the original 1080p source, then resize once below.
            ox1,oy1,ox2,oy2=map(int,box)
            draw_color=colors.get(display_team,(190,190,190))
            if court:map_players.append({'track':player['track'],'team':display_team,'player_id':decision['player_id'] if decision else None,'label':f"#{decision['jersey']}" if decision else f"T{player['track']}",'foot':[(ox1+ox2)/2,oy2],'source':player['source']})
            cv2.ellipse(image,(int((ox1+ox2)/2),min(1060,oy2)),(25,9),0,0,360,draw_color,3,cv2.LINE_AA)
            if v2:
                for xx,yy,sx,sy in [(ox1,oy1,1,1),(ox2,oy1,-1,1),(ox1,oy2,1,-1),(ox2,oy2,-1,-1)]:
                    cv2.line(image,(xx,yy),(xx+sx*15,yy),draw_color,2);cv2.line(image,(xx,yy),(xx,yy+sy*15),draw_color,2)
            label=f"#{decision['jersey']} {decision['name']}" if decision else f"{display_team or 'PLAYER'} T{player['track']}"
            lx=max(8,ox1);ly=max(30,oy1-15)
            size=.72
            tw,th=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,size,2)[0]
            lx=min(lx,max(8,1910-tw));ly=max(th+10,ly)
            for _ in range(5):
                rect=(lx,ly-th-6,lx+tw+8,ly+8)
                if not any(rect[0]<r[2] and rect[2]>r[0] and rect[1]<r[3] and rect[3]>r[1] for r in label_rectangles):break
                ly=max(th+10,ly-th-15)
            label_rectangles.append((lx,ly-th-6,lx+tw+8,ly+8))
            cv2.rectangle(image,(lx-4,ly-th-6),(min(1918,lx+tw+5),ly+5),(24,35,43),-1)
            if v2:
                cv2.line(image,(min(1910,lx+tw//2),ly+7),(int((ox1+ox2)/2),max(0,oy1+10)),draw_color,1,cv2.LINE_AA)
            text(image,label,lx,ly,size,draw_color,2)
        drawn_counts.append({'t':t,**frame_team_counts})
        # Show only current observed ball detections near live players or rim.
        viable=[]
        for ball in frame.get('ball',[]):
            if ball['class_id']!=0 or ball['confidence']<.4:continue
            x1,y1,x2,y2=ball['box'];cx,cy=(x1+x2)/2,(y1+y2)/2
            if not (170<cy<940 and x2-x1<65 and y2-y1<65):continue
            near_person=any(p['box'][0]-80<=cx<=p['box'][2]+80 and p['box'][1]-100<=cy<=p['box'][3]+50 for p in frame['players'])
            near_rim=any(abs(cx-(r['box'][0]+r['box'][2])/2)<200 and abs(cy-(r['box'][1]+r['box'][3])/2)<200 for r in frame['rim'])
            if near_person or near_rim:viable.append(ball)
        ball_status='unknown'
        if v2:
            record=ball_data['frames'][fi];point=record['point'];ball_status=record['status']
            if point is not None:
                point=np.array(point);following=ball_data['frames'][min(fi+1,len(frames)-1)]
                if following['point'] is not None and following['scene']==record['scene'] and following['t']>record['t']:
                    alpha=np.clip((t-record['t'])/(following['t']-record['t']),0,1);point=(1-alpha)*point+alpha*np.array(following['point'])
                center=tuple(np.rint(point).astype(int));estimated=ball_status in ('predicted','interpolated')
                if estimated:
                    for angle in range(0,360,60):cv2.ellipse(image,center,(19,19),0,angle,angle+30,(0,180,255),3,cv2.LINE_AA)
                else:cv2.circle(image,center,18,(0,220,255),3,cv2.LINE_AA)
                cv2.circle(image,center,2,(0,220,255),-1)
        elif viable:
            ball=max(viable,key=lambda b:b['confidence']);a,b,c,d=ball['box']
            cv2.circle(image,(int((a+c)/2),int((b+d)/2)),18,(0,210,255),3,cv2.LINE_AA)
        if court:draw_keypoints(image,court_data['frames'][fi])
        canvas=np.full((960,1680,3),(22,30,37),np.uint8)
        canvas[:720,:1280]=cv2.resize(image,(1280,720))
        canvas[:,1280:]=(30,41,50)
        text(canvas,'SCOUTING REVIEW',1300,40,.75,(145,235,195),2)
        text(canvas,'Slovenia / Serbia',1300,74,.65)
        text(canvas,'Q4 sample - 41 seconds',1300,108,.50,(171,188,200))
        text(canvas,'LIVE COURT MAP' if court else 'PLAYER TRACKING' if v2 else 'PLAYER NAMES',1300,137 if court else 160,.48,(145,235,195))
        if not court:text(canvas,'T = track ID, not jersey number' if v2 else 'Multi-view OCR + visual review',1300,187,.45)
        if v2 and not court:
            text(canvas,f"SLO {frame_team_counts['SLO']} / SRB {frame_team_counts['SRB']} / unresolved {frame_team_counts['unknown']}",1300,220,.43)
        for j,pid in enumerate(dict.fromkeys(visible) if not court else []):
            p=roster[pid];text(canvas,f"{p['team']} #{p['jersey']} {p['name']}",1300,(250 if v2 else 220)+j*30,.43,colors[p['team']])
        if v2:text(canvas,f'Ball: {ball_status.replace("_"," ")}',1300,415,.46,(0,210,255))
        if court:
            row=interpolate_calibration(court_data['frames'][fi],court_data['frames'][min(fi+1,len(frames)-1)],t)
            paused=refined and row['homography'] is None and last_mapped_t is not None
            if paused:
                draw_paused_map(canvas,last_mapped,t-last_mapped_t);mapped=[]
            else:
                mapped=draw_live_map(canvas,row,map_players)
                if row['homography'] is not None:last_mapped=mapped;last_mapped_t=t
            map_records.append({'t':t,'scene':row['scene'],'calibration_status':row['status'],'players':mapped,'paused_snapshot_time_s':last_mapped_t if paused else None})
            text(canvas,'Green: SLO   Blue: SRB   Gray: unresolved',1300,361,.39)
            text(canvas,'# = confirmed jersey; T = local track ID',1300,382,.39)
            text(canvas,'Positions approximate; review-assisted map',1300,401,.37,(171,188,200))
        text(canvas,'SELECTED REVIEWED SHOTS' if refined else 'REVIEWED SHOT COUNTS',1300,450,.46 if refined else .49,(145,235,195))
        totals=count_shots(events,until=t)
        for j,pid in enumerate(['SRB:7','SLO:1','SLO:22']):
            p=roster[pid];stats=totals.get(pid,{'fgm':0,'fga':0,'points':0})
            text(canvas,f"{p['name']}  #{p['jersey']}",1300,485+j*62,.46)
            text(canvas,f"FG {stats['fgm']}/{stats['fga']}     PTS {stats['points']}",1300,510+j*62,.48,colors[p['team']])
        text(canvas,'3 selected events; other touches not audited' if refined else 'Sample totals, not full-game stats',1300,700,.36 if refined else .43,(171,188,200))
        if court:
            text(canvas,'SHOT LOCATIONS - REVIEWED' if refined else 'SHOT ZONES - REVIEWED',1300,723,.44,(145,235,195))
            draw_shot_map(canvas,shot_locations['shots'],t,y=735)
            text(canvas,'1 Lucic made / 2 Grosic miss / 3 Petkovski made',1300,936,.32)
            text(canvas,'Takeoff estimates; rings = review tolerance' if refined else 'Shaded paint = zone only, not release point',1300,954,.35,(171,188,200))
        else:text(canvas,'SOURCE & REVIEW',1300,765,.47,(145,235,195))
        for j,line in enumerate([] if court else ['Counts: video + official play-by-play','Tracks remain when jerseys are unreadable.','Ball: solid = detection / image track.','Dashed = short prediction / interpolation.','Long occlusions remain unresolved.'] if v2 else ['Counts: video + official play-by-play','Automatic proposals remain separate.','Unreadable identities stay unnamed.','Ball ring: current model observation.','No claim of unattended accuracy.']):
            text(canvas,line,1300,797+j*27,.40,(190,204,213))
        text(canvas,'AI-ASSISTED FILM REVIEW',22,759,.66,(145,235,195),2)
        text(canvas,f'Excerpt {t:.1f}s  |  '+('Both teams tracked; uncertain positions marked  |  ' if v2 else 'Names and counts reviewed  |  ')+'Normal-speed playback',22,793,.47,(185,203,214))
        if court:
            text(canvas,'Court: yellow rings = detected line intersections; cyan crosses = registered landmarks.',22,942,.41,(185,203,214))
            text(canvas,'Names: jersey review + roster/reference help. Shot points: reviewed takeoff estimates.' if jerseys else 'Reviewed anchors + automatic floor matching. Shot points are reviewed takeoff estimates.' if refined else 'Calibration starts from reviewed anchors. Shot outcomes and zones are reference-assisted.',22,923,.41,(185,203,214))
        for j,event in enumerate(events):
            done=t>=event['time_s'];color=(145,235,195) if done else (108,128,141)
            label=f"Q4 {event['game_clock']}   {event['name']}   {event['outcome'].upper() if done else 'awaiting play'}"
            text(canvas,label,25,835+j*38,.55,color)
        encoder.stdin.write(canvas.tobytes())
        if index in [25,150,200,300,500,700,825,925,1000]:cv2.imwrite(str(ROOT/'output'/(output_dir if court else 'continuity_v2' if v2 else '.')/f'meeting_frame_{index}.jpg'),canvas)
        if index%250==0:print(f'Rendered {index}/{round((end-start)*fps)} frames',flush=True)
finally:
    capture.release();encoder.stdin.close()
    if encoder.wait()!=0:raise RuntimeError('Video encoder failed')
summary={'video':destination.name,'scope':{'excerpt_start_s':start,'excerpt_end_s':end,'duration_s':end-start},'count_source':'reviewed_video_plus_official_play_by_play','automatic_counts':False,'events':events,'sample_totals':count_shots(events),'rendered_player_ids':sorted(rendered_names),'identity_sources':tracks['identities'] if v2 else decisions,'suppressed_team_conflicts':suppressed,'team_track_frames':team_track_frames,'frame_counts':drawn_counts,'ball_status_counts':ball_data['counts'] if v2 else None}
summary['identity_stats']=identity_stats
if jerseys:summary['identity_sources']=jersey_reviews
(ROOT/'output'/output_dir/'meeting_sample.json' if court else ROOT/('output/continuity_v2/meeting_sample.json' if v2 else 'output/meeting_sample.json')).write_text(json.dumps(summary,indent=2),encoding='utf-8')
if court:
    (ROOT/'output'/output_dir/'mapped_positions.json').write_text(json.dumps({'frames':map_records,'units':'approximate court meters','method':'bottom center of player box projected onto calibrated court plane; paused snapshots excluded from live positions','shot_locations':shot_locations,'calibration_provenance':court_data['method']}))
    with (ROOT/'output'/output_dir/'player_positions.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['excerpt_time_s','scene','track_id','team','reviewed_player_id','x_m_approx','y_m_approx','calibration_status'])
        for f in map_records:
            for p in f['players']:writer.writerow([f['t'],f['scene'],p['track'],p['team'],p['player_id'],*p['court_m_approx'],f['calibration_status']])
print(json.dumps({'video':str(destination),'named_players':sorted(rendered_names),'sample_totals':summary['sample_totals']}),flush=True)
