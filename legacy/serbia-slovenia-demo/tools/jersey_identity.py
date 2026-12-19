"""Time-bounded reviewed identities; never carry one identity over a whole reused track."""
def reviewed_identity(track,t,reviews):
    found=[r for r in reviews if r['track']==track and r['start_s']<=t<=r['end_s'] and r['review_status']=='approved']
    return found[0] if found and len({r['player_id'] for r in found})==1 else None

def excluded_track(track,t,exclusions):
    return any(r['track']==track and r['start_s']<=t<=r['end_s'] for r in exclusions)

def resolve_duplicate_identities(candidates):
    """If two boxes claim one person, withhold both rather than duplicating the name."""
    counts={}
    for c in candidates.values():
        if c:counts[c['player_id']]=counts.get(c['player_id'],0)+1
    return {track:c if c and counts[c['player_id']]==1 else None for track,c in candidates.items()}
