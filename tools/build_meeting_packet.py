"""Export a shareable excerpt evaluation packet with separate evidence layers."""

import argparse, bisect, csv, hashlib, html, json, os, shutil, zipfile
from pathlib import Path
from basketball_ai.stats import aggregate_events
from basketball_ai.scoreboard import validate_scoreboard
from basketball_ai.automatic_shooting import seconds


def video_context_at(rows, t):
    supported = [r for r in rows if r["status"] == "temporally_supported"]
    times = [r["video_time_s"] for r in supported]
    i = bisect.bisect_right(times, t)
    if i == 0 or i == len(times):
        return dict(
            video_game_clock=None,
            period=None,
            CAN_score=None,
            FRA_score=None,
            clock_basis="unresolved",
        )
    a, b = supported[i - 1 : i + 1]
    dt = b["video_time_s"] - a["video_time_s"]
    delta = seconds(a["clock"]) - seconds(b["clock"])
    clock = None
    if 0 < dt <= 6 and a["period"] == b["period"]:
        if delta == 0:
            value = seconds(a["clock"])
            clock = f"{value//60}:{value%60:02d}"
        elif 0.8 <= delta / dt <= 1.2:
            value = round(seconds(a["clock"]) - (t - a["video_time_s"]) * delta / dt)
            clock = f"{value//60}:{value%60:02d}"
    same_score = all(a.get(k) == b.get(k) for k in ["CAN", "FRA"])
    return dict(
        video_game_clock=clock,
        period=a["period"] if clock else None,
        CAN_score=a.get("CAN") if same_score else None,
        FRA_score=a.get("FRA") if same_score else None,
        clock_basis="video OCR bracket estimate" if clock else "unresolved",
    )


FIELDS = [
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
    "OREB",
    "DREB",
    "REB",
    "AST",
    "TO",
    "STL",
    "BLK",
    "PF",
    "+/-",
    "EFF",
]


def ai_box_rows(roster, counts, dribbles):
    dr = {r["player_id"]: r for r in dribbles}
    rows = []
    for p in roster:
        s = counts.get(p["player_id"], {})
        has = s.get("detected_attempts", 0) > 0
        row = {**p, **{k: s.get(k) if has else None for k in FIELDS}}
        row.update(
            ai_detected_attempts=s.get("detected_attempts", 0),
            unresolved_outcomes=s.get("unknown_outcomes", 0),
            unresolved_shot_types=s.get("unknown_shot_types", 0),
            AI_detected_dribbles=dr.get(p["player_id"], {}).get("detected_dribbles"),
            AI_possible_bounces=dr.get(p["player_id"], {}).get("possible_dribbles"),
            scope="Video seconds [0,362), opening excerpt only",
            status="Partial attributed detections; blanks mean unknown, zero is not a verified full-game zero",
            pending="Rebounds, assists, turnovers, steals, blocks, fouls, lineups, plus/minus and EFF remain unvalidated",
        )
        rows.append(row)
    return rows


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def add_reference_columns(ai_rows, official, excerpt_comparison):
    excerpt = {f"{r['team']}:{r['jersey']}": r for r in excerpt_comparison}
    result = []
    for source in ai_rows:
        row = dict(source)
        pid = row["player_id"]
        row.update(
            {
                f"reference_excerpt_{k}": excerpt.get(pid, {}).get(
                    "official_excerpt_" + k
                )
                for k in FIELDS
            }
        )
        row.update(
            {f"reference_full_game_{k}": official.get(pid, {}).get(k) for k in FIELDS}
        )
        row["reference_scope_note"] = (
            "Reference columns are separate from AI detections; full-game values cannot be compared directly with excerpt counts"
        )
        result.append(row)
    return result


def player_summary_rows(ai_rows, shots, dribbles):
    rows = []
    for p in ai_rows:
        pid = p["player_id"]
        rows.append(
            {
                "Player": p["name"],
                "Team": p["team"],
                "Jersey": p["jersey"],
                "Points": p["PTS"],
                "Baskets made (FGM)": p["FGM"],
                "Field goal attempts": p["FGA"],
                "Two pointers made": p["2PM"],
                "Two pointers attempted": p["2PA"],
                "Three pointers made": p["3PM"],
                "Three pointers attempted": p["3PA"],
                "Free throws made": p["FTM"],
                "Free throws attempted": p["FTA"],
                "Dribbles detected": p["AI_detected_dribbles"],
                "Possible bounces": p["AI_possible_bounces"],
                "Offensive rebounds": p["OREB"],
                "Defensive rebounds": p["DREB"],
                "Total rebounds": p["REB"],
                "Assists": p["AST"],
                "Turnovers": p["TO"],
                "Steals": p["STL"],
                "Blocks": p["BLK"],
                "Deflections": None,
                "Personal fouls": p["PF"],
                "Plus minus": p["+/-"],
                "Efficiency": p["EFF"],
                "Shot event IDs": "; ".join(
                    e["id"] for e in shots if e.get("player_id") == pid
                ),
                "Dribble event IDs": "; ".join(
                    e["id"]
                    for e in dribbles
                    if e.get("player_id") == pid and e["status"] == "detected"
                ),
                "Scope": p["scope"],
                "Count status": p["status"],
            }
        )
    return rows


def main():
    a = argparse.ArgumentParser()
    for k in ["data", "outputs", "control", "video", "packet"]:
        a.add_argument("--" + k, type=Path, required=True)
    a.add_argument("--shooting", type=Path)
    a.add_argument("--evaluation", type=Path)
    a.add_argument("--candidate-dir", type=Path)
    a.add_argument("--progress-csv", type=Path)
    args = a.parse_args()
    out = args.packet
    out.mkdir(parents=True, exist_ok=True)
    if args.progress_csv:
        shutil.copy2(
            args.progress_csv, out / "Detection progress - before and after.csv"
        )
    if args.candidate_dir:
        for name in [
            "Missing stats - review candidates.csv",
            "Missing stats - readiness.csv",
        ]:
            shutil.copy2(args.candidate_dir / name, out / name)
    roster = json.loads(
        (args.outputs / "automatic_v1/roster_identity_only.json").read_text()
    )
    names = {r["player_id"]: r for r in roster}
    shooting_path = (
        args.shooting or args.outputs / "automatic_v1/run_04/predictions.json"
    )
    evaluation_path = (
        args.evaluation
        or args.outputs / "automatic_v1/run_04/comparison/evaluation.json"
    )
    shooting = json.loads(shooting_path.read_text())
    evaluation = json.loads(evaluation_path.read_text())
    assert (
        evaluation["summary"]["prediction_sha256"]
        == hashlib.sha256(shooting_path.read_bytes()).hexdigest()
    )
    control = json.loads(args.control.read_text())
    official = json.loads((args.data / "official_full_game.json").read_text())[
        "players"
    ]
    ai = ai_box_rows(roster, shooting["player_counts"], control["player_dribbles"])
    write_csv(
        out / "AI detected box score - excerpt.csv",
        add_reference_columns(ai, official, evaluation["player_comparison"]),
    )
    write_csv(
        out / "Player box score - our detections.csv",
        player_summary_rows(ai, shooting["events"], control["events"]),
    )
    write_csv(
        out / "Official box score - full game reference.csv",
        [
            {
                **p,
                **{k: official.get(p["player_id"], {}).get(k) for k in FIELDS},
                "scope": "Full game; official reference transcription, not AI predictions",
            }
            for p in roster
        ],
    )
    comp = evaluation["player_comparison"]
    write_csv(out / "AI vs official - same excerpt.csv", comp)
    excerpt = []
    for row in comp:
        p = next(
            p
            for p in roster
            if p["team"] == row["team"] and str(p["jersey"]) == str(row["jersey"])
        )
        excerpt.append(
            {
                **p,
                **{k: row.get("official_excerpt_" + k) for k in FIELDS},
                "scope": "Same [0,362) excerpt; reference shooting events; other categories not labelled",
            }
        )
    write_csv(out / "Official shooting - same excerpt reference.csv", excerpt)
    shutil.copy2(
        args.data / "q1_shot_reference.csv",
        out / "Official timestamped shooting events - excerpt.csv",
    )

    scoreboard = validate_scoreboard(
        json.loads(
            (args.outputs / "scoreboard_v2/scoreboard_observations.json").read_text()
        )
    )
    write_csv(
        out / "AI scoreboard observations.csv",
        [
            {
                k: r.get(k)
                for k in [
                    "video_time_s",
                    "clock",
                    "period",
                    "CAN",
                    "FRA",
                    "status",
                    "reason",
                ]
            }
            for r in scoreboard
        ],
    )

    def event_row(e, kind):
        context = video_context_at(scoreboard, e["video_time_s"])
        return {
            "event_id": e["id"],
            "event_type": kind,
            "video_timestamp_s": e["video_time_s"],
            **context,
            "video_game_clock": e.get("game_clock_video")
            or context["video_game_clock"],
            "official_game_clock": None,
            "player_id": e.get("player_id"),
            "player_name": names.get(e.get("player_id"), {}).get("name"),
            "team": e.get("team"),
            "status": e.get("status"),
            "shot_value": e.get("shot_value"),
            "made": e.get("made"),
            "decision_timestamp_s": e.get(
                "decision_time_s", e.get("confirmed_after_s")
            ),
            "uncertainty": "; ".join(e.get("uncertainty_reasons", [])),
            "scope": "Opening excerpt; automatic predictions",
        }

    events = [event_row(e, "shot") for e in shooting["events"]] + [
        event_row(e, "dribble") for e in control["events"]
    ]
    events.sort(key=lambda e: e["video_timestamp_s"])
    write_csv(out / "AI timestamped event ledger.csv", events)
    write_csv(out / "AI player dribble counts.csv", control["player_dribbles"])
    s = evaluation["summary"]
    precision = s["attempt_temporal_precision"]
    recall = s["attempt_temporal_recall"]
    metrics = [
        {
            "metric": "Attempt temporal precision",
            "value": precision * 100,
            "unit": "percent",
            "scope": "Same excerpt, ±3s, development evaluation",
            "target_90_met": precision >= 0.9,
        },
        {
            "metric": "Attempt temporal recall",
            "value": recall * 100,
            "unit": "percent",
            "scope": "Same excerpt, ±3s, development evaluation",
            "target_90_met": recall >= 0.9,
        },
        {
            "metric": "Attempt temporal F1",
            "value": 200 * precision * recall / (precision + recall),
            "unit": "percent",
            "scope": "Timing only; not identity or outcome accuracy",
            "target_90_met": 2 * precision * recall / (precision + recall) >= 0.9,
        },
        {
            "metric": "Jointly correct shot, player, value and outcome",
            "value": s["fully_correct_events"],
            "unit": f"of {s['reference_attempts']} reference attempts",
            "scope": "Frozen shooting run; unknown fields not repaired",
            "target_90_met": False,
        },
        {
            "metric": "Visible controller coverage",
            "value": control["summary"]["live_view_control_coverage_pct"],
            "unit": "percent",
            "scope": "Coverage, not accuracy; unresolved time excluded from shares",
            "target_90_met": False,
        },
        {
            "metric": "Dribble precision and recall",
            "value": None,
            "unit": "Not independently measured",
            "scope": "Needs exhaustive held-out bounce labels",
            "target_90_met": False,
        },
    ]
    write_csv(out / "Accuracy and coverage summary.csv", metrics)
    content = json.loads((args.outputs / "reports/report_content.json").read_text())
    reviewed = json.loads((args.outputs / "verified/reviewed_shots.json").read_text())[
        "events"
    ]
    reviewed_counts = aggregate_events(reviewed)["players"]
    write_csv(
        out / "Reviewed shooting box score - excerpt.csv",
        [
            {
                **p,
                **{
                    k: (
                        reviewed_counts.get(p["player_id"], {}).get(k)
                        if k in FIELDS[:13]
                        else None
                    )
                    for k in FIELDS
                },
                "scope": "Reviewed/reference-assisted shot ledger, opening excerpt only; not automatic AI results",
                "pending": "Non-shooting metrics and missing players remain unknown",
            }
            for p in roster
        ],
    )
    reports = []
    for p in roster:
        existing = next(
            (
                r
                for r in content["reports"]
                if any(p["name"] in m for m in r["metadata"])
            ),
            None,
        )
        sections = existing["sections"] if existing else {}
        row = {
            **p,
            "scope": "Opening excerpt only",
            "status": "Draft; reviewed/reference observations and AI counts remain distinct",
        }
        ev = [e for e in reviewed if e["player_id"] == p["player_id"]]
        shooting_text = (
            "Pending: no sufficiently reviewed shooting sample for this player."
        )
        if ev:
            clocks = ", ".join(e.get("game_clock_official", "?") for e in ev)
            shooting_text = f"The reviewed excerpt contains {len(ev)} shot attempts attributed to this player. Their game-clock references are {clocks}. These are reviewed/reference-assisted observations, separate from the automatic CSV counts. A complete shooting assessment and full-game AI totals remain pending."
        for key in [
            "BODY/ATHLETICISM",
            "SHOOTING",
            "POSITION OFFENSE",
            "DEFENSE/REBOUNDING",
            "MISCELLANEOUS",
            "OVERALL RATING",
        ]:
            row[key] = (
                " ".join(sections[key])
                if key in sections
                else (
                    shooting_text
                    if key == "SHOOTING"
                    else "Pending: insufficient validated film evidence for a supported assessment."
                )
            )
        reports.append(row)
    write_csv(out / "Player scouting reports - drafts.csv", reports)
    for src in [
        "France Canada - Scouting Reports.docx",
        "France Canada - Scouting Reports.pdf",
    ]:
        if (args.outputs / "reports" / src).exists():
            shutil.copy2(
                args.outputs / "reports" / src, out / ("Existing draft - " + src)
            )
    statuses = [
        {
            "game": "France vs Canada",
            "status": "Opening 362 seconds processed; full game and complete player stats pending",
            "video": "https://www.youtube.com/watch?v=LW87yF2KZ-U",
            "official": "https://www.fiba.basketball/en/events/fiba-u17-basketball-world-cup-2026/games/132947-CAN-FRA#boxscore",
        },
        {
            "game": "France vs USA",
            "status": "Not processed; no accuracy claim",
            "video": "https://www.youtube.com/watch?v=ignUn4xeR90",
            "official": "https://www.fiba.basketball/en/events/fiba-u17-basketball-world-cup-2026/games/114411-USA-FRA#boxscore",
        },
        {
            "game": "France vs Lithuania",
            "status": "Not processed; no accuracy claim",
            "video": "https://www.youtube.com/watch?v=qm-ORZETWII",
            "official": "https://www.fiba.basketball/en/events/fiba-u17-basketball-world-cup-2026/games/132941-FRA-LTU#boxscore",
        },
    ]
    write_csv(out / "Three game readiness.csv", statuses)
    readme = """MEETING PACKET — likely meeting Friday, December 18, 2026

This packet covers only video seconds [0,362), not a full game. Ninety percent accuracy has NOT been demonstrated. The other two matches have not been processed.

Player box score - our detections.csv is the plain-language per-player output. In the technical AI box-score CSV, reference_excerpt_* and reference_full_game_* columns are reference values alongside the original unchanged AI fields; they are not predictions. Baskets made means field goals made, with free throws separate. Steals, blocks and deflections are separate defensive categories rather than an invented tackles total.

Open index.html for the video and downloads. AI CSVs contain partial detected counts; blanks mean unavailable. Official full-game data and same-excerpt references are separate files. Full-game totals cannot be compared directly with an excerpt. Current dribble/controller metrics lack an exhaustive independent event reference; coverage is not accuracy.

The video preserves the previously accepted review-assisted names, reviewed approximate shot zones and shooting display. Header control/dribble metrics come from the separate automatic inference run. Displayed reviewed shooting figures must not be represented as independent AI accuracy. Existing Word/PDF reports are the previously generated reference-assisted drafts, not newly validated full-game evaluations. The CSV report drafts keep unsupported sections pending.

To assess a 90%+ target, agree the metric and test scope with Michael. Evaluate held-out event precision/recall, joint player/outcome/value attribution and coverage, counting unresolved/missed events. Exclude training/review examples from the held-out test. Rebounds, assists, defensive events, fouls and lineup-derived metrics require separate validation. A box-score match alone does not establish correct event detection.

No timesheet, bank details, credentials, personal correspondence, model binaries or private client templates are included. The CSV bundle ZIP excludes the large video; share the video separately or use this complete folder.
"""
    (out / "README.txt").write_text(readme, encoding="utf-8")
    if args.video.exists():
        dest = out / "demo.mp4"
        if not dest.exists():
            os.link(args.video, dest)
        elif not os.path.samefile(dest, args.video):
            raise FileExistsError("Packet already contains another video")
    esc = html.escape
    links = "".join(
        f'<li><a href="{esc(f.name,quote=True)}">{esc(f.name)}</a></li>'
        for f in sorted(out.iterdir())
        if f.suffix in [".csv", ".docx", ".pdf", ".txt"]
    )
    links += '<li><a href="CSV and report bundle.zip">Download CSV and report bundle ZIP</a></li>'
    rows = "".join(
        "<tr>"
        + "".join(
            f'<td>{esc(str(row.get(k) if row.get(k) is not None else "Pending"))}</td>'
            for k in ["team", "jersey", "name", "PTS", "FGA", "AI_detected_dribbles"]
        )
        + "</tr>"
        for row in ai
    )
    page = f"""<!doctype html><meta charset="utf-8"><title>France–Canada · evaluation packet</title><style>body{{background:#0b1320;color:#ecf2f8;font:16px Segoe UI,sans-serif;max-width:1250px;margin:35px auto;padding:20px}}a{{color:#80bcff}}.cards{{display:flex;gap:16px}}.card{{background:#121f30;border:1px solid #26374a;border-radius:14px;padding:22px;flex:1}}h1{{font-size:34px}}small,p{{color:#b5c5d5;line-height:1.6}}strong{{color:#f0cd83}}video{{width:100%;margin:22px 0;border-radius:12px}}td,th{{padding:12px;border-bottom:1px solid #26374a;text-align:left}}table{{width:100%;border-collapse:collapse}}input{{padding:12px;background:#121f30;color:white;border:1px solid #45596c;width:300px}}li{{margin:12px 0}}</style><h1>France–Canada · evaluation packet</h1><p>Opening excerpt · 362 seconds of analysis · meeting preparation for December 18</p><div class="cards"><div class="card"><h2>{control['summary']['detected_dribbles']} detected / {control['summary']['possible_dribbles']} possible</h2><p>Incomplete video-derived bounce estimates. Player identities can remain unresolved.</p></div><div class="card"><h2>{control['summary']['live_view_control_coverage_pct']}% control coverage</h2><p>Coverage measures visible evidence, not accuracy or overall possession share.</p></div><div class="card"><h2>90% target: not met</h2><p>Shot timing precision {precision:.1%}, recall {recall:.1%}. Joint player/value/outcome: 0 of 18.</p></div></div><video controls preload="metadata" src="demo.mp4"></video><p><strong>Video layers:</strong> accepted review-assisted names and shot display; automatic partial control/dribble header. Three-game full analysis remains unfinished.</p><h2>Detected player counts</h2><p>Partial detections only. Pending does not mean zero. Download the CSVs for all fields and uncertainty.</p><input id="q" placeholder="Filter player or team" oninput="document.querySelectorAll('tbody tr').forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(this.value.toLowerCase()))"><table><thead><tr><th>Team</th><th>#</th><th>Player</th><th>AI PTS</th><th>AI FGA</th><th>AI dribbles</th></tr></thead><tbody>{rows}</tbody></table><h2>Reports and comparisons</h2><ul>{links}</ul><p>Use README.txt for scope, validation limits and the proposed accuracy gate. Unsupported scouting claims remain pending.</p>"""
    page = page.replace(
        "Joint player/value/outcome: 0 of 18.",
        f"Joint player/value/outcome: {s['fully_correct_events']} of {s['reference_attempts']}.",
    )
    (out / "index.html").write_text(page, encoding="utf-8")
    with zipfile.ZipFile(
        out / "CSV and report bundle.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in [".csv", ".txt", ".docx", ".pdf"]:
                z.write(f, f.name)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = {
        "scope": "Excerpt [0,362), not full game",
        "meeting_date": "2026-12-18 likely",
        "target_90_achieved": False,
        "control_prediction_sha256": sha(args.control),
        "shooting_prediction_sha256": sha(shooting_path),
        "files": [f.name for f in out.iterdir()],
        "csv_row_counts": {
            "AI players": len(ai),
            "official players": len(roster),
            "report drafts": len(reports),
            "events": len(events),
        },
        "video_name": args.video.name,
        "private_financial_data_included": False,
    }
    (out / "packet_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
