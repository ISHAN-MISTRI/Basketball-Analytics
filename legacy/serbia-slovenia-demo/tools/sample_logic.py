"""Review-gated identities and event totals, independent of rendering."""
from collections import defaultdict


def count_shots(events, until=float('inf')):
    totals=defaultdict(lambda:{'fgm':0,'fga':0,'three_pm':0,'three_pa':0,'points':0})
    seen={}
    for event in events:
        if event.get('review_status')!='approved' or event['time_s']>until:
            continue
        key=event['id']
        if key in seen:
            if seen[key]!=event:
                raise ValueError(f'Conflicting duplicate event {key}')
            continue
        seen[key]=event
        if event['shot_value'] not in (2,3) or event['outcome'] not in ('made','missed'):
            raise ValueError('Accepted field-goal events need a 2/3 value and a reviewed outcome')
        made=int(event['outcome']=='made')
        player=totals[event['player_id']]
        player['fga']+=1;player['fgm']+=made;player['points']+=made*event['shot_value']
        if event['shot_value']==3:
            player['three_pa']+=1;player['three_pm']+=made
    return dict(totals)


def identity_at(track,time_s,decisions):
    matches=[d for d in decisions if d['track']==track and d['start_s']<=time_s<=d['end_s'] and d['review_status']=='approved']
    if len({d['player_id'] for d in matches})>1:
        return None
    return matches[0] if matches else None
