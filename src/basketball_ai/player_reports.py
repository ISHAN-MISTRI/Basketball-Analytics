"""Evidence-bounded scouting drafts in Michael's six-section structure."""

SECTIONS = (
    "Body/athleticism",
    "Shooting",
    "Position offense",
    "Defense/rebounding",
    "Miscellaneous",
    "Overall rating",
)


def counted(value, singular, plural=None):
    return f"{value} {singular if value == 1 else plural or singular + 's'}"


def build_player_report(person, official, reviewed_events, dribbles, descriptions):
    pid = person["player_id"]
    events = [
        e
        for e in reviewed_events
        if e["player_id"] == pid and 0 <= e["video_time_s"] < 300
    ]
    shots = [e for e in events if e["shot_value"] in (2, 3)]
    free_throws = [e for e in events if e["shot_value"] == 1]
    makes = sum(e["made"] for e in shots)
    points = sum(e["shot_value"] * e["made"] for e in events)
    finishes = [
        e
        for e in shots
        if e["made"]
        and any(
            word in descriptions.get(e.get("reference_id"), "")
            for word in ["dunk", "layup", "under basket"]
        )
    ]
    if finishes:
        event = finishes[0]
        kind = (
            "dunk"
            if "dunk" in descriptions.get(event.get("reference_id"), "")
            else "finish near the basket"
        )
        body = [
            f"The reviewed clip includes a made {kind} at {event['game_clock_official']} on the game clock.",
            "That provides one limited view of his movement around the rim.",
            "Height, weight and reach have not been verified.",
            "An athleticism grade remains pending broader film review.",
        ]
    elif events:
        body = [
            f"Available clip evidence is limited to {counted(len(events), 'reviewed shooting action')}.",
            "This evidence does not establish speed, strength or leaping ability.",
            "Height, weight and reach remain unverified.",
            "An athleticism grade is pending additional film.",
        ]
    else:
        body = [
            "No player-specific physical assessment is supported by this excerpt.",
            "Height, weight and reach have not been verified.",
            "The full-game box score cannot establish speed or strength.",
            "An athleticism grade is pending broader film review.",
        ]
    s = official
    shooting = [
        f"Official full game: {counted(s['PTS'], 'point')} on {s['FGM']}-{s['FGA']} from the field.",
        f"Shot {s['2PM']}-{s['2PA']} from two and {s['3PM']}-{s['3PA']} from three.",
        (
            f"Went {s['FTM']}-{s['FTA']} at the line."
            if s["FTA"]
            else "No free-throw attempt was recorded."
        ),
        (
            f"In the reviewed clip, had {points} points on {makes}-{len(shots)} from the field and {sum(e['made'] for e in free_throws)}-{len(free_throws)} at the line."
            if events
            else "No shooting action is attributed to him in the retained five-minute review ledger."
        ),
        "Release mechanics and shot selection still need player-specific review.",
    ]
    if finishes:
        offense_example = (
            "The reviewed finish supplies one example of scoring near the basket."
        )
    elif any(e["made"] and e["shot_value"] == 3 for e in events):
        offense_example = "The reviewed sample includes a made three-pointer."
    elif events:
        offense_example = (
            "The reviewed actions offer only a small sample of his shot creation."
        )
    else:
        offense_example = (
            "No reviewed clip sequence establishes his ball-screen or off-ball role."
        )
    detected = dribbles.get("detected_dribbles")
    dribble_sentence = (
        f"The AI attributed {counted(detected, 'partial clip dribble detection')} to him."
        if detected is not None
        else "A reliable player-specific dribble count is not available."
    )
    offense = [
        f"The full-game line shows {counted(s['AST'], 'assist')} against {counted(s['TO'], 'turnover')}.",
        offense_example,
        dribble_sentence,
        "Position and offensive role remain pending player-specific film review.",
    ]
    defense = [
        f"Official full-game total was {counted(s['REB'], 'rebound')}: {s['OREB']} offensive and {s['DREB']} defensive.",
        f"Also recorded {counted(s['STL'], 'steal')} and {counted(s['BLK'], 'block')}.",
        f"Was charged with {counted(s['PF'], 'personal foul')}.",
        "Matchup defense, rotations and box-out technique remain pending film review.",
    ]
    miscellaneous = [
        "This draft covers France versus Canada in the supplied U17 game.",
        f"Player identity follows the retained roster: {person['team']} #{person['jersey']}.",
        f"Official plus/minus was {s['+/-']:+d} and efficiency was {s['EFF']}.",
        "Biography, minutes and substitution history are unverified in this report.",
    ]
    if s["PTS"] >= 20 and s["REB"] >= 10:
        summary = "Scoring and rebounding stand out in his full-game statistical line."
    elif s["AST"] >= 5:
        summary = (
            "Passing production is a notable part of his full-game statistical line."
        )
    elif s["PTS"] == 0:
        summary = "No points were recorded in his official full-game line."
    else:
        summary = f"His full-game contribution included {counted(s['PTS'], 'point')} and {counted(s['REB'], 'rebound')}."
    rating = [
        summary,
        f"The retained clip ledger has {counted(len(events), 'shooting action')} attributed to him.",
        "Overall grade and professional projection remain pending.",
        "Review a longer sample before setting a role or development conclusion.",
    ]
    sections = dict(
        zip(SECTIONS, [body, shooting, offense, defense, miscellaneous, rating])
    )
    if any(not 4 <= len(sentences) <= 6 for sentences in sections.values()):
        raise ValueError("Each section requires four to six authored sentences")
    return dict(
        **person,
        sections=sections,
        evidence_ids=[e["id"] for e in events],
        status="AI-generated evidence draft; qualitative grades require review",
        scope="Reviewed video [0,300) seconds; separate official full-game totals; partial AI dribbles",
    )
