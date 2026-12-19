"""Presentation-only composition of the accepted v5 film and unchanged review data."""
import bisect,hashlib,json,subprocess
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from court_geometry import court_lines
from sample_logic import count_shots
cv2.setNumThreads(2)
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/presentation_v6';OUT.mkdir(exist_ok=True)
source=ROOT/'output/michael_jersey_names_sample.mp4';summary=json.loads((ROOT/'output/jersey_v5/meeting_sample.json').read_text());mapped=json.loads((ROOT/'output/jersey_v5/mapped_positions.json').read_text());ball=json.loads((ROOT/'output/continuity_v2/ball_path.json').read_text())['frames'];ball_times=[r['t'] for r in ball]
BG='#0b1320';PANEL='#121f30';LINE='#26374a';FG='#ecf2f8';MUTED='#a4b5c8';GREEN='#8be5ac';BLUE='#80bcff';GOLD='#f0cd83';CORAL='#f5a49b'
TEAM={'SLO':GREEN,'SRB':BLUE}
fonts={}
def font(size,bold=False):
    key=(size,bold)
    if key not in fonts:fonts[key]=ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf' if bold else 'C:/Windows/Fonts/segoeui.ttf',size)
    return fonts[key]
def label(draw,text,xy,size=20,color=FG,bold=False):draw.text(xy,text,font=font(size,bold),fill=color)
def pill(draw,text,x,y,color=GREEN,bg='#1b352e',size=16):
    w=draw.textbbox((0,0),text,font=font(size,True))[2]+28;draw.rounded_rectangle((x,y,x+w,y+32),radius=16,fill=bg);label(draw,text,(x+14,y+4),size,color,True);return w
def base_court(im,rect):
    x,y,w,h=rect;d=ImageDraw.Draw(im);d.rounded_rectangle((x,y,x+w,y+h),radius=10,fill='#0d1927')
    scale=min((w-28)/28,(h-24)/15);ox=x+(w-28*scale)/2;oy=y+(h-15*scale)/2
    for line in court_lines():d.line([(ox+a*scale,oy+b*scale) for a,b in line],fill='#45596c',width=2,joint='curve')
    return ox,oy,scale
def live_map(im,row,last,age):
    rect=(1352,170,512,285);ox,oy,s=base_court(im,rect);d=ImageDraw.Draw(im);used=[]
    paused=row['paused_snapshot_time_s'] is not None
    for p in (last if paused else row['players']):
        a,b=p['court_m_approx'];x,y=ox+a*s,oy+b*s;color='#718092' if paused else TEAM.get(p['team'],'#a4b5c8');named=p['player_id'] is not None
        d.ellipse((x-6,y-6,x+6,y+6),fill=color if named and not paused else '#0d1927',outline=color,width=2)
        if named and not paused:
            number=p['player_id'].split(':')[1];text='#'+number;box=d.textbbox((0,0),text,font=font(14,True));tw=box[2];th=17
            for dx,dy in [(10,-20),(10,8),(-tw-10,-20),(-tw-10,8),(10,-37)]:
                lx=max(rect[0]+6,min(rect[0]+rect[2]-tw-6,x+dx));ly=max(rect[1]+4,min(rect[1]+rect[3]-th-4,y+dy));r=(lx-3,ly,lx+tw+3,ly+th)
                if not any(r[0]<q[2] and r[2]>q[0] and r[1]<q[3] and r[3]>q[1] for q in used):break
            used.append(r);d.line((x,y,lx,ly+8),fill=color,width=1);d.rounded_rectangle(r,radius=3,fill='#142335');label(d,text,(lx,ly-2),14,color,True)
    if paused:
        d.rounded_rectangle((1392,360,1824,438),radius=9,fill='#1d2938');label(d,'PAUSED · LAST WIDE VIEW',(1410,373),19,GOLD,True);label(d,f'{age:.1f}s ago · ghost markers are not live',(1410,402),17,MUTED)
def shot_map(im,shots,t):
    ox,oy,s=base_court(im,(1352,610,512,268));d=ImageDraw.Draw(im)
    for i,shot in enumerate(shots):
        if t<shot['visible_after_s']:continue
        a,b=shot['court_m_approx'];x,y=ox+a*s,oy+b*s;r=shot['tolerance_radius_m']*s;color=GREEN if shot['outcome']=='made' else CORAL
        d.ellipse((x-r,y-r,x+r,y+r),outline=color,width=1)
        if shot['outcome']=='made':d.ellipse((x-5,y-5,x+5,y+5),fill=color)
        else:d.line((x-5,y-5,x+5,y+5),fill=color,width=3);d.line((x-5,y+5,x+5,y-5),fill=color,width=3)
        dx,dy=(18,24) if i==2 else (18,-28);d.line((x,y,x+dx,y+dy+8),fill=color,width=1);d.rounded_rectangle((x+dx-4,y+dy,x+dx+21,y+dy+26),radius=5,fill=PANEL);label(d,str(i+1),(x+dx,y+dy),17,color,True)

background=Image.new('RGB',(1920,1080),BG);d=ImageDraw.Draw(background)
label(d,'FILM ROOM',(32,19),15,GREEN,True);label(d,'Slovenia vs Serbia',(32,43),35,FG,True);label(d,'Q4  /  41-second sample',(456,57),20,MUTED)
pill(d,'REVIEW-ASSISTED SAMPLE',1451,40,GREEN);pill(d,'25 FPS',1747,40,MUTED,'#1b293b')
d.line((32,103,1888,103),fill=LINE,width=1)
label(d,'GAME FILM',(32,120),17,MUTED,True)
d.rounded_rectangle((1318,119,1888,505),radius=16,fill=PANEL,outline=LINE)
label(d,'Live court positions',(1352,130),25,FG,True)
for x,col,text in [(1360,GREEN,'Slovenia'),(1517,BLUE,'Serbia'),(1663,MUTED,'Identity pending')]:
    d.ellipse((x,477,x+8,485),fill=col);label(d,text,(x+18,466),16,MUTED)
d.rounded_rectangle((1318,525,1888,1030),radius=16,fill=PANEL,outline=LINE)
label(d,'Selected shot locations',(1352,544),25,FG,True);label(d,'Reviewed takeoff estimates',(1352,576),17,MUTED)
for i,text in enumerate(['1   Lucic · made','2   Grosic · missed','3   Petkovski · made']):
    label(d,text,(1352,895+i*30),19,CORAL if i==1 else GREEN)
label(d,'Rings show review tolerance, not exact accuracy.',(1352,997),16,MUTED)
label(d,'#  Jersey number',(32,874),18,FG,True);label(d,'T  Local track ID',(240,874),18,MUTED);label(d,'Solid ball ring: observed / image tracked · dashed: short estimate',(440,876),16,MUTED)
label(d,'SELECTED REVIEWED PLAYS',(32,911),15,MUTED,True)
label(d,'Names use jersey review + roster/reference help. Positions and shot points are estimates.',(32,1043),16,MUTED)
label(d,'3 selected events · not every attempt in the clip',(1430,1043),16,MUTED)

capture=cv2.VideoCapture(str(source));destination=ROOT/'output/michael_presentation_sample.mp4'
encoder=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','25','-i','pipe:0','-c:v','libx264','-preset','fast','-crf','19','-pix_fmt','yuv420p','-an','-movflags','+faststart',str(destination)],stdin=subprocess.PIPE)
last=[];last_t=75;render_totals=[]
try:
    for i,row in enumerate(mapped['frames']):
        ok,frame=capture.read()
        if not ok:raise RuntimeError('v5 source ended early')
        t=row['t'];im=background.copy();im.paste(Image.fromarray(cv2.cvtColor(frame[:720,:1280],cv2.COLOR_BGR2RGB)),(32,152));d=ImageDraw.Draw(im)
        state=ball[max(0,bisect.bisect_right(ball_times,t)-1)]['status'];text={'unknown':'Ball unresolved','detected':'Ball detected','image_tracked':'Ball image tracked','predicted':'Ball estimated','interpolated':'Ball estimated'}[state]
        label(d,f'{t-75:04.1f}s / 41.0s',(1060,121),17,MUTED);pill(d,text,785,115,GOLD,'#2b2a25',14)
        live_map(im,row,last,t-last_t)
        if row['paused_snapshot_time_s'] is None:last=row['players'];last_t=t
        d=ImageDraw.Draw(im);paused=row['paused_snapshot_time_s'] is not None;pill(d,'PAUSED' if paused else 'LIVE',1770,132,GOLD if paused else GREEN,'#2b2a25' if paused else '#1b352e',13)
        shot_map(im,mapped['shot_locations']['shots'],t)
        totals=count_shots(summary['events'],until=t);render_totals.append(totals)
        for j,event in enumerate(summary['events']):
            x=32+j*428;pid=event['player_id'];team,jersey=pid.split(':');stats=totals.get(pid,{'fgm':0,'fga':0,'points':0});done=t>=event['time_s'];color=TEAM[team]
            d=ImageDraw.Draw(im);d.rounded_rectangle((x,938,x+410,1028),radius=12,fill=PANEL,outline=LINE);d.rounded_rectangle((x,952,x+4,1013),radius=2,fill=color)
            label(d,f'{team}  #{jersey}  ·  Q4 {event["game_clock"]}',(x+18,947),14,color,True);label(d,event['name'],(x+18,970),22,FG,True)
            label(d,f'{stats["fgm"]}/{stats["fga"]} FG   {stats["points"]} PTS',(x+18,997),20,MUTED,True)
            status=event['outcome'].upper() if done else 'UP NEXT';pill(d,status,x+290,949,GREEN if done and event['outcome']=='made' else CORAL if done else MUTED,'#1c2b3c',12)
        encoder.stdin.write(im.tobytes())
        if i in [25,150,500,700,925,1000]:im.save(OUT/f'frame_{i}.jpg',quality=94)
        if i%250==0:print(f'Presentation render {i}/1025',flush=True)
finally:
    capture.release();encoder.stdin.close()
    if encoder.wait():raise RuntimeError('Presentation encoder failed')
report={'video':destination.name,'duration_s':41,'fps':25,'resolution':[1920,1080],'source_video':source.name,'presentation_only':True,'frame_count':len(mapped['frames']),'final_counts':render_totals[-1],'named_player_ids':summary['rendered_player_ids'],'source_data_sha256':hashlib.sha256((ROOT/'output/jersey_v5/mapped_positions.json').read_bytes()).hexdigest(),'layout':'1280x720 film, larger live court + shot maps, horizontal selected-player stat cards. Underlying evidence and counters unchanged.'}
(OUT/'render_manifest.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
