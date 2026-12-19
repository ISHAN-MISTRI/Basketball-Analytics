"""Validate transcribed official data and build the reference demo payload."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT / 'data/source_manifest.json').read_text(encoding='utf-8'))
with (ROOT / 'data/official_players.csv').open(encoding='utf-8', newline='') as stream:
    players = list(csv.DictReader(stream))
count_fields = ['points', 'oreb', 'dreb', 'reb', 'ast', 'pf', 'to', 'stl', 'blk', 'plus_minus', 'eff']
checks = []
seen = set()
for player in players:
    key = (player['team'], player['jersey'])
    if key in seen:
        raise ValueError(f'Duplicate player identity: {key}')
    seen.add(key)
    player['player_id'] = ':'.join(key)
    for field in count_fields:
        player[field] = int(player[field])
    for field in ['fg', 'two_pt', 'three_pt', 'ft']:
        made, attempted = map(int, player[field].split('/'))
        if not 0 <= made <= attempted:
            raise ValueError(f'Invalid shooting values for {key}: {field}')
        player[field + '_made'] = made
        player[field + '_attempted'] = attempted
    expected_points = 2 * player['two_pt_made'] + 3 * player['three_pt_made'] + player['ft_made']
    if expected_points != player['points']:
        raise ValueError(f'Points do not reconcile for {key}')
    for suffix in ['made', 'attempted']:
        if player['fg_' + suffix] != player['two_pt_' + suffix] + player['three_pt_' + suffix]:
            raise ValueError(f'Field goals do not reconcile for {key}')
    if player['reb'] != player['oreb'] + player['dreb']:
        raise ValueError(f'Rebounds do not reconcile for {key}')
    player['source'] = 'official_box_score'
    player['scope'] = 'full_game'
    player['video_identity_verified'] = False

for team, reference in manifest['team_reference'].items():
    selected = [p for p in players if p['team'] == team]
    for field in ['points', 'oreb', 'dreb', 'reb', 'ast', 'pf', 'to', 'stl', 'blk']:
        total = sum(p[field] for p in selected)
        if field in ['oreb', 'dreb', 'to']:
            total += reference.get('team_' + field, 0)
        elif field == 'reb':
            total += reference['team_oreb'] + reference['team_dreb']
        if total != reference[field]:
            raise ValueError(f'{team} {field}: {total} != official {reference[field]}')
    for field in ['fg', 'two_pt', 'three_pt', 'ft']:
        actual = '/'.join(str(sum(p[field + '_' + s] for p in selected)) for s in ['made', 'attempted'])
        if actual != reference[field]:
            raise ValueError(f'{team} {field}: {actual} != official {reference[field]}')
    checks.append(f'{team}: all supplied shooting and counted team totals reconcile, including team rebounds/turnovers')

with (ROOT / 'data/reference_events_q4.csv').open(encoding='utf-8', newline='') as stream:
    events = list(csv.DictReader(stream))
for event in events:
    if (event['team'], event['jersey']) not in seen:
        raise ValueError(f'Event cannot be resolved to a reference player: {event}')
    event['player_name'] = next(p['name'] for p in players if (p['team'],p['jersey']) == (event['team'],event['jersey']))
reviewed = json.loads((ROOT / 'data/reviewed_events.json').read_text(encoding='utf-8'))
payload = {'manifest': manifest, 'players': players, 'checks': checks, 'events': events, 'reviewed_events': reviewed}
(ROOT / 'data/reference.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
(ROOT / 'reference-data.js').write_text('window.REFERENCE = ' + json.dumps(payload) + ';\n', encoding='utf-8')
(ROOT / 'output').mkdir(exist_ok=True)
(ROOT / 'output/reference_validation.json').write_text(json.dumps({'passed': True, 'player_rows': len(players), 'checks': checks}, indent=2), encoding='utf-8')
print(f'Validated {len(players)} player rows; all team shooting and counted totals reconcile.')
