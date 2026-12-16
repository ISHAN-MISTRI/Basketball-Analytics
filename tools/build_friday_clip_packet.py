"""Package a frozen clip experiment; comparison never rewrites AI predictions."""

import argparse
import html
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from basketball_ai.model import sha256
from basketball_ai.stats import aggregate_events
from build_meeting_packet import ai_box_rows, write_csv, video_context_at
from basketball_ai.scoreboard import validate_scoreboard


def main():
    p = argparse.ArgumentParser()
    for key in [
        "demo",
        "shots",
        "control",
        "baseline-evaluation",
        "baseline-control",
        "dense-before",
        "dense-after",
        "scoreboard",
        "video",
        "roadmap",
    ]:
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    root = a.demo
    if (root / "meeting.html").exists():
        raise FileExistsError("Choose a fresh packet")
    state = json.loads((root / "demo_state.json").read_text())
    shots = json.loads(a.shots.read_text())
    control = json.loads(a.control.read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    assert sha256(a.shots) == manifest["input_sha256"]["shots"]
    assert sha256(a.control) == manifest["input_sha256"]["control"]
    before = json.loads(a.baseline_evaluation.read_text())["summary"]
    after = json.loads((root / "evaluation.json").read_text())["summary"]
    bc = json.loads(a.baseline_control.read_text())["summary"]
    ac = control["summary"]
    assert state["scope"]["end_s"] == 300
    assert control["scope"]["clip_end_s"] == 300
    assert shots["scope"]["clip_end_s"] == 300
    bball = Counter(
        f["status"] for f in json.loads(a.dense_before.read_text())["frames"]
    )
    aball = Counter(
        f["status"] for f in json.loads(a.dense_after.read_text())["frames"]
    )
    metrics = [
        ("Neural ball observations", bball["detected"], aball["detected"]),
        (
            "Visible live-control coverage (%)",
            bc["live_view_control_coverage_pct"],
            ac["live_view_control_coverage_pct"],
        ),
        ("Detected dribble cycles", bc["detected_dribbles"], ac["detected_dribbles"]),
        (
            "Player-attributed detected dribbles",
            bc["detected_dribbles"] - bc["unidentified_detected_dribbles"],
            ac["detected_dribbles"] - ac["unidentified_detected_dribbles"],
        ),
        ("Shot proposals", before["predicted_attempts"], after["predicted_attempts"]),
        (
            "Time-matched attempts",
            before["temporally_matched"],
            after["temporally_matched"],
        ),
        (
            "Correct matched shooters",
            before["player_id"]["correct"],
            after["player_id"]["correct"],
        ),
        (
            "Wrong matched shooters",
            before["player_id"]["wrong"],
            after["player_id"]["wrong"],
        ),
        (
            "Unresolved matched shooters",
            before["player_id"]["unknown"],
            after["player_id"]["unknown"],
        ),
        (
            "Correct matched outcomes",
            before["made"]["correct"],
            after["made"]["correct"],
        ),
        ("Wrong matched outcomes", before["made"]["wrong"], after["made"]["wrong"]),
        (
            f"Fully correct shot events out of {after['reference_attempts']}",
            before["fully_correct_events"],
            after["fully_correct_events"],
        ),
    ]
    write_csv(
        root / "Progress - same five minute clip.csv",
        [dict(metric=k, before=b, after=c) for k, b, c in metrics],
    )
    rows = ai_box_rows(
        state["roster"], shots["player_counts"], control["player_dribbles"]
    )
    for row in rows:
        row["scope"] = "Video [0,300) seconds only"
        row["source"] = "automatic_prediction_partial_counts"
    write_csv(root / "AI detected player box score.csv", rows)
    ref = aggregate_events(
        json.loads((root / "reference_events.json").read_text())["events"]
    )["players"]
    shooting = [
        "PTS",
        "FGM",
        "FGA",
        "FG%",
        "2PM",
        "2PA",
        "2P%",
        "3PM",
        "3PA",
        "3P%",
        "FTM",
        "FTA",
        "FT%",
    ]
    comparison = []
    for row in rows:
        entry = {k: row[k] for k in ["player_id", "team", "jersey", "name"]}
        expected = ref.get(row["player_id"], {})
        for key in shooting:
            actual = expected.get(key, None if "%" in key else 0)
            entry["AI_detected_" + key] = row.get(key)
            entry["reference_" + key] = actual
            entry["difference_" + key] = (
                row[key] - actual
                if row.get(key) is not None and actual is not None
                else None
            )
        entry["scope"] = (
            "[0,300) seconds; partial AI counts vs reviewed reference shooting"
        )
        entry["reference_basis"] = (
            "Previously reviewed, reference-assisted film ledger; not a held-out benchmark"
        )
        comparison.append(entry)
    write_csv(root / "AI vs reference player shooting.csv", comparison)
    for name in [
        "AI Dribble Events.csv",
        "AI Player Dribble Counts.csv",
        "AI Possession Intervals.csv",
    ]:
        shutil.copyfile(a.control.parent / name, root / name)
    scoreboard = validate_scoreboard(json.loads(a.scoreboard.read_text()))
    events = []
    for e in shots["events"] + control["events"]:
        context = video_context_at(scoreboard, e["video_time_s"])
        events.append(
            dict(
                id=e["id"],
                type=e["type"],
                video_time_s=e["video_time_s"],
                player_id=e.get("player_id"),
                team=e.get("team"),
                game_clock=e.get("game_clock_video") or context["video_game_clock"],
                period=context["period"],
                CAN_score=context["CAN_score"],
                FRA_score=context["FRA_score"],
                made=e.get("made"),
                shot_value=e.get("shot_value"),
                status=e["status"],
                source="automatic_prediction",
                reference_values_used=False,
            )
        )
    write_csv(
        root / "AI timestamped events.csv",
        sorted(events, key=lambda e: e["video_time_s"]),
    )
    scouting = []
    for row in rows:
        pid = row["player_id"]
        s = shots["player_counts"][pid]
        dr = next(r for r in control["player_dribbles"] if r["player_id"] == pid)
        n = s["detected_attempts"]
        resolved = s["fully_resolved_attempts"]
        text = (
            f"The model attributed {n} shot attempts to {row['name']} in this five-minute clip. "
            f"{resolved} attempts have a resolved outcome and shot value. "
            f"It counted {s['FGM']} made field goals and {s['PTS']} points among the resolved detections. "
            "These are partial automatic counts; missed events, attribution errors and unresolved outcomes can change the totals."
            if n
            else "No confidently attributed shooting event is available in this run. "
            "That does not establish that the player took no shots. Shooting mechanics have not been evaluated. "
            "Film review is required before making a scouting judgment."
        )
        scouting.append(
            dict(
                player_id=pid,
                team=row["team"],
                jersey=row["jersey"],
                name=row["name"],
                **{
                    "Body/athleticism": "Not assessed from confirmed player-specific evidence.",
                    "Shooting": text,
                    "Position offense": "Off-ball and decision-making evaluation requires film review.",
                    "Defense/rebounding": "Candidate actions remain unvalidated and are excluded from totals.",
                    "Miscellaneous": f"Player-attributed dribble detections: {dr['detected_dribbles'] if dr['detected_dribbles'] is not None else 'unresolved'}. These are partial observations, not a certified total.",
                    "Overall rating": "No overall grade assigned from this incomplete automatic evidence.",
                },
                evidence_ids="; ".join(
                    e["id"] for e in events if e["player_id"] == pid
                ),
                scope="[0,300) seconds",
                status="Evidence draft, not a complete scouting evaluation",
            )
        )
    write_csv(root / "Player scouting evidence - drafts.csv", scouting)
    shutil.copyfile(a.video, root / "demo_share.mp4")
    assert sha256(a.video) == sha256(root / "demo_share.mp4")
    shutil.copyfile(a.roadmap, root / "Roadmap.md")
    table = (
        "<table><tr><th>Measure</th><th>Before</th><th>Now</th></tr>"
        + "".join(
            f"<tr><td>{html.escape(k)}</td><td>{b}</td><td>{c}</td></tr>"
            for k, b, c in metrics
        )
        + "</table>"
    )
    links = "".join(
        f'<li><a href="{quote(path.name)}">{html.escape(path.name)}</a></li>'
        for path in sorted(root.iterdir())
        if path.suffix in [".csv", ".md"]
    )
    (root / "meeting.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>France Canada progress</title>'
        "<style>body{font:17px Segoe UI;background:#0b1320;color:#ecf2f8;max-width:1280px;margin:auto;padding:32px;line-height:1.5}a{color:#80bcff}video{width:100%}td,th{border:1px solid #45596c;padding:10px;text-align:left}table{border-collapse:collapse;width:100%}section{background:#121f30;padding:24px;margin:24px 0;border-radius:12px}</style>"
        '<h1>France–Canada: five-minute progress demonstration</h1><video controls src="demo_share.mp4"></video>'
        "<p>The video retains the accepted reviewed presentation, names and court geometry. New automatic results are in the files below; the movie is unchanged.</p>"
        "<section><h2>Measured progress</h2>"
        + table
        + f"<p>Both comparisons cover the same five minutes. Timing precision is {after['attempt_temporal_precision']:.1%}, recall {after['attempt_temporal_recall']:.1%}, using a {after['temporal_tolerance_s']:g}-second tolerance. Only {after['fully_correct_events']} of {after['reference_attempts']} reference attempts are fully correct; 90% automatic accuracy is not achieved. Dribble/possession accuracy has not been independently labelled. Neural observation count is not accuracy.</p></section>"
        '<section><h2>Review and files</h2><p><a href="index.html">Open event reviewer</a> (requires the local server).</p><ul>'
        + links
        + f"</ul></section><section><h2>What remains</h2><p>{after['missed_reference_attempts']} attempts are missed and {after['unmatched_predictions']} proposals have no reference match. Putback sequences and possible replay duplication still need work. Fouls, substitutions, complete plus/minus and non-shooting totals are not validated. Scouting notes are evidence drafts; complete new Word evaluations have not been generated.</p></section>",
        encoding="utf-8",
    )
    manifest["meeting_packet"] = {
        "selected_shots_sha256": sha256(a.shots),
        "control_sha256": sha256(a.control),
        "video_sha256": sha256(root / "demo_share.mp4"),
        "same_interval_comparison": True,
        "scope_seconds": 300,
        "fully_correct_shots": after["fully_correct_events"],
        "target_90_percent_achieved": False,
        "all_stat_detectors_complete": False,
        "new_model_training_performed": False,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (root / "README.txt").write_text(
        "Open meeting.html in Chrome for the overview, then use index.html through the local review server.\n"
        "This is a five-minute development sample. The movie preserves the prior reviewed presentation; new automatic counts are separate CSVs.\n"
        "Use the same-interval comparison, not the full-game box score, to evaluate these detections.\n"
        "Scouting CSVs are incomplete evidence drafts. No new complete Word report or 90% accuracy is claimed.\n",
        encoding="utf-8",
    )
    with zipfile.ZipFile(root / "Data and reports.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for path in root.iterdir():
            if path.is_file() and path.suffix in [
                ".csv",
                ".json",
                ".md",
                ".txt",
                ".html",
            ]:
                z.write(path, path.name)
    print(json.dumps(manifest["meeting_packet"], indent=2))


if __name__ == "__main__":
    main()
