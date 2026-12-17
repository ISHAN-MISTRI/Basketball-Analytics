"""Read-only cross-artifact checks for the saved five-minute meeting packet."""

import argparse
from collections import Counter
import csv
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from basketball_ai.automatic_shooting import aggregate_predictions
from basketball_ai.combined_boxscore import BOX_SCORE_METRICS, combined_boxscore_rows
from basketball_ai.model import sha256
from basketball_ai.player_reports import build_player_report
from basketball_ai.stats import aggregate_events
from evaluate_automatic_shooting import evaluate

SHOOTING = (
    "PTS",
    "FGM",
    "FGA",
    "2PM",
    "2PA",
    "3PM",
    "3PA",
    "FTM",
    "FTA",
    "FG%",
    "2P%",
    "3P%",
    "FT%",
)
ADDITIONAL = ("OREB", "DREB", "REB", "AST", "TO", "STL", "BLK", "PF")
VIDEO_HASH = "0bf57e95da592bc48c339fb4fee0c73d288dc43c58bcd16e5d8752f53a8953b8"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def equal(a, b):
    if a in (None, "") or b in (None, ""):
        return a in (None, "") and b in (None, "")
    try:
        return abs(float(a) - float(b)) < 1e-8
    except (ValueError, TypeError):
        return str(a) == str(b)


def audit(repo, packet, url=None, decode=False):
    checks, errors = [], []

    def check(condition, label):
        (checks if condition else errors).append(label)

    state = read(packet / "demo_state.json")
    roster = state["roster"]
    people = {p["player_id"]: p for p in roster}
    check(len(people) == len(roster) == 24, "24 unique preserved roster identities")
    round_state = read(repo / "outputs/france-canada/round_state.json")[
        "resume_checkpoint"
    ]
    base = repo / "outputs/france-canada"
    shot_path = base / round_state["selected_shots"] / "predictions.json"
    control_path = base / round_state["selected_control"] / "possession_dribbles.json"
    shots, control = read(shot_path), read(control_path)
    official = read(repo / "data/france-canada/official_full_game.json")
    ref = read(packet / "reference_events.json")["events"]
    manifest = read(packet / "manifest.json")
    check(
        sha256(packet / "demo_share.mp4") == VIDEO_HASH,
        "Accepted video bytes unchanged (includes names and 2D court)",
    )
    for key, path in [("shots", shot_path), ("control", control_path)]:
        check(
            sha256(path) == manifest["input_sha256"][key], f"Frozen {key} source hash"
        )
    check(
        all(
            0 <= e["video_time_s"] < 300
            for e in shots["events"] + control["events"] + ref
        ),
        "All analysis events lie inside [0,300) seconds",
    )
    for output in [shots, control]:
        check(
            all(
                output.get(k) is False
                for k in [
                    "reads_official_statistics",
                    "reads_reviewed_events",
                    "reads_reviewed_identities",
                ]
            ),
            "Automatic output declares source isolation",
        )

    # Independent statistical identities, before checking their rendered copies.
    for pid, s in official["players"].items():
        check(
            s["FGM"] == s["2PM"] + s["3PM"] and s["FGA"] == s["2PA"] + s["3PA"],
            f"{pid}: field-goal arithmetic",
        )
        check(
            s["PTS"] == 2 * s["2PM"] + 3 * s["3PM"] + s["FTM"],
            f"{pid}: scoring arithmetic",
        )
        eff = (
            s["PTS"]
            + s["REB"]
            + s["AST"]
            + s["STL"]
            + s["BLK"]
            - (s["FGA"] - s["FGM"])
            - (s["FTA"] - s["FTM"])
            - s["TO"]
        )
        check(
            s["REB"] == s["OREB"] + s["DREB"] and s["EFF"] == eff,
            f"{pid}: rebound/EFF arithmetic",
        )
        for pct, made, attempted in [
            ("FG%", "FGM", "FGA"),
            ("2P%", "2PM", "2PA"),
            ("3P%", "3PM", "3PA"),
            ("FT%", "FTM", "FTA"),
        ]:
            expected = 100 * s[made] / s[attempted] if s[attempted] else None
            check(equal(s[pct], expected), f"{pid}: {pct} arithmetic")
    check(
        {
            team: sum(
                s["PTS"]
                for pid, s in official["players"].items()
                if people[pid]["team"] == team
            )
            for team in ["CAN", "FRA"]
        }
        == {"CAN": 76, "FRA": 97},
        "Official player points sum to CAN 76 / FRA 97",
    )

    csvs = {p.name: rows(p) for p in packet.glob("*.csv")}
    for name, data in csvs.items():
        check(all(None not in r for r in data), f"{name}: valid CSV column alignment")
        for r in data:
            if r.get("player_id") in people:
                person = people[r["player_id"]]
                check(
                    all(
                        r.get(k) in (None, "") or r[k] == str(person[k])
                        for k in ["name", "team", "jersey"]
                    ),
                    f"{name}: identity {r['player_id']}",
                )

    def compare(name, expected, metrics):
        data = csvs[name]
        actual = {r["player_id"]: r for r in data}
        check(
            len(actual) == len(data) == 24 and set(actual) == set(people),
            name + ": complete unique roster",
        )
        for pid in people:
            for key in metrics:
                check(
                    equal(actual.get(pid, {}).get(key), expected[pid].get(key)),
                    f"{name}: {pid} {key}",
                )

    for name in [
        "Official full-game box score - reference.csv",
        "Official box score - full game reference.csv",
    ]:
        compare(name, official["players"], BOX_SCORE_METRICS)
    compare(
        "Official player additional stats - full game.csv",
        official["players"],
        ADDITIONAL,
    )
    combined, _ = combined_boxscore_rows(official, roster, control)
    compare(
        "All player stats - combined box score.csv",
        {r["player_id"]: r for r in combined},
        tuple(combined[0]),
    )
    recomputed = aggregate_predictions(shots["events"], roster)
    check(
        recomputed == shots["player_counts"],
        "AI player totals independently reaggregate from frozen events",
    )
    ai = {
        r["player_id"]: {
            k: r.get(k) if r["detected_attempts"] else None for k in BOX_SCORE_METRICS
        }
        for r in recomputed.values()
    }
    compare("AI detected player box score.csv", ai, SHOOTING)
    compare("AI shooting - five minute clip.csv", recomputed, SHOOTING)
    reviewed = aggregate_events(ref)["players"]
    expected = {
        pid: {
            k: reviewed.get(pid, {}).get(k, None if "%" in k else 0) for k in SHOOTING
        }
        for pid in people
    }
    for name in [
        "Complete reviewed shooting box score.csv",
        "Reviewed shooting - five minute clip.csv",
    ]:
        compare(name, expected, SHOOTING)
    check(
        len(csvs["Complete reviewed shot events.csv"]) == len(ref) == 16,
        "16 reviewed attempts, including 14 field goals and 2 free throws",
    )
    for r, event in zip(csvs["Complete reviewed shot events.csv"], ref):
        check(
            all(
                equal(r[k], event[v])
                for k, v in [
                    ("event_id", "id"),
                    ("video_time_s", "video_time_s"),
                    ("player_id", "player_id"),
                    ("made", "made"),
                    ("shot_value", "shot_value"),
                    ("game_clock", "game_clock_official"),
                ]
            ),
            "Reviewed event CSV matches source " + event["id"],
        )
    dribbles = {r["player_id"]: r for r in control["player_dribbles"]}
    compare(
        "AI Player Dribble Counts.csv",
        dribbles,
        ("detected_dribbles", "possible_dribbles"),
    )
    check(
        len(csvs["AI Dribble Events.csv"]) == len(control["events"]),
        "Dribble event CSV has every frozen proposal",
    )
    for r, e in zip(csvs["AI Dribble Events.csv"], control["events"]):
        check(
            all(
                equal(r[k], e.get(k))
                for k in ["id", "status", "player_id", "video_time_s"]
            ),
            "Dribble source event " + e["id"],
        )
    counts = Counter(e["status"] for e in control["events"])
    check(
        counts["detected"] == 13
        and sum(r["detected_dribbles"] or 0 for r in dribbles.values()) == 10,
        "13 detected dribbles; 10 named and 3 unattributed",
    )
    for pid, d in dribbles.items():
        check(
            sum(
                e["status"] == "detected" and e.get("player_id") == pid
                for e in control["events"]
            )
            == (d["detected_dribbles"] or 0),
            "Player dribbles reaggregate from events " + pid,
        )
    timestamped = csvs["AI timestamped events.csv"]
    source_events = {e["id"]: e for e in shots["events"] + control["events"]}
    check(
        len(timestamped) == len(source_events) == 66,
        "Timestamped export contains all 18 shots and 48 bounce proposals",
    )
    for r in timestamped:
        e = source_events[r["id"]]
        check(
            all(
                equal(r[k], e.get(k))
                for k in [
                    "type",
                    "video_time_s",
                    "player_id",
                    "team",
                    "made",
                    "shot_value",
                    "status",
                ]
            )
            and r["reference_values_used"] == "False",
            "Timestamped event " + r["id"],
        )
    for r in csvs["Clip vs full-game non-shooting stats.csv"]:
        check(
            all(
                equal(
                    r["official_full_game_" + k], official["players"][r["player_id"]][k]
                )
                and r["AI_clip_" + k] == r["reviewed_clip_" + k] == ""
                for k in ADDITIONAL
            ),
            "Non-shooting reference vs unknown clip scope " + r["player_id"],
        )
    for r in csvs["Official team additional stats - full game.csv"]:
        if r["row_kind"] == "sum_of_player_totals":
            check(
                all(
                    equal(
                        r[k],
                        sum(
                            s[k]
                            for pid, s in official["players"].items()
                            if people[pid]["team"] == r["team"]
                        ),
                    )
                    for k in ADDITIONAL
                ),
                "Team player totals " + r["team"],
            )
    check(
        all(
            0 <= float(r["start_s"]) <= float(r["end_s"]) <= 300
            for r in csvs["AI Possession Intervals.csv"]
        ),
        "Possession intervals stay in the clip",
    )
    intervals = csvs["AI Possession Intervals.csv"]
    check(
        all(
            abs(float(a["end_s"]) - float(b["start_s"])) < 0.0001
            for a, b in zip(intervals, intervals[1:])
        ),
        "Possession intervals have no gaps or overlaps",
    )
    comparisons, evaluation = evaluate(shots["events"], ref)
    stored = read(packet / "evaluation.json")
    check(
        all(stored["summary"].get(k) == v for k, v in evaluation.items()),
        "Evaluation recomputed: 14 timing matches, 5 fully correct, 4 extra, 2 missed",
    )
    check(
        stored["events"] == comparisons,
        "Every stored shot comparison matches recomputation",
    )
    check(
        len(csvs["Every reviewed shot vs AI.csv"]) == 16
        and len(csvs["Unmatched AI shot proposals.csv"])
        == evaluation["unmatched_predictions"],
        "Comparison CSVs include all reference events and unmatched predictions",
    )
    for r in csvs["AI vs reference player shooting.csv"]:
        for k in SHOOTING:
            av, rv = ai[r["player_id"]].get(k), expected[r["player_id"]][k]
            check(
                equal(r["AI_detected_" + k], av)
                and equal(r["reference_" + k], rv)
                and equal(
                    r["difference_" + k],
                    av - rv if av is not None and rv is not None else None,
                ),
                "Same-clip comparison " + r["player_id"] + " " + k,
            )

    narrative = read(packet / "Player scouting reports.json")["reports"]
    descriptions = {
        r["id"]: r["description"]
        for r in rows(repo / "data/france-canada/q1_shot_reference.csv")
    }
    all_ref = read(base / "verified/reviewed_shots.json")["events"]
    reports_manifest = read(packet / "word_reports_manifest.json")
    qa = read(repo / "outputs/player_reports_v3/qa_summary.json")
    check(
        qa["visual_pages_checked"] == 24 and qa["template_preservation_passed"],
        "All 24 unchanged Word files retain completed visual/template review",
    )
    csv_narrative = {
        r["player_id"]: r for r in csvs["Player scouting reports - narrative.csv"]
    }
    check(
        len(narrative) == len(list(packet.glob("*.docx"))) == 24,
        "Exactly 24 Word reports and narrative records",
    )
    for report, entry in zip(narrative, reports_manifest["reports"]):
        pid = report["player_id"]
        fresh = build_player_report(
            people[pid], official["players"][pid], all_ref, dribbles[pid], descriptions
        )
        check(report == fresh, "Report uses current scoped source evidence " + pid)
        path = packet / entry["filename"]
        check(sha256(path) == entry["sha256"], "Word file hash " + pid)
        check(
            path.read_bytes()
            == (repo / "outputs/player_reports_v3/reports" / path.name).read_bytes(),
            "Word bytes match visually reviewed final " + pid,
        )
        with ZipFile(path) as z:
            tree = ET.fromstring(z.read("word/document.xml"))
            text = " ".join(
                t.text or ""
                for t in tree.iter(
                    "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"
                )
            )
        for title, sentences in report["sections"].items():
            check(
                4 <= len(sentences) <= 6
                and " ".join(sentences) in text
                and csv_narrative[pid][title] == " ".join(sentences),
                "Word/CSV/JSON section alignment " + pid + " " + title,
            )
    for name in ["All player Word reports.zip", "Data and reports.zip"]:
        with ZipFile(packet / name) as z:
            check(z.testzip() is None, name + ": ZIP integrity")
            check(
                len([n for n in z.namelist() if n.endswith(".docx")]) == 24,
                name + ": 24 Word files",
            )
            check(
                all(
                    (packet / n).is_file() and z.read(n) == (packet / n).read_bytes()
                    for n in z.namelist()
                ),
                name + ": every bundled file matches current loose file",
            )
    page = (packet / "boxscores.html").read_text(encoding="utf-8")
    match = re.search(
        r'<script id="data" type="application/json">(.*?)</script>', page, re.S
    )
    if match:
        embedded = json.loads(match[1])
        for key, name in embedded["files"].items():
            expected_rows = csvs[name]
            if key == "ai":
                expected_rows = [
                    {**r, "DRIBBLES": r.get("AI_detected_dribbles")}
                    for r in expected_rows
                ]
            check(
                embedded["rows"][key] == expected_rows,
                "Portable viewer embeds current CSV " + key,
            )
    else:
        check(False, "Portable box-score payload readable")

    if url:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        def get(route):
            return opener.open(url.rstrip("/") + route, timeout=15)

        live = json.load(get("/api/projects/france-canada"))
        check(
            live["roster"] == roster
            and live["reports"] == csvs["Player scouting reports - narrative.csv"],
            "Live app roster and all 24 narrative reports match packet",
        )
        for key, name in [
            ("combined", "All player stats - combined box score.csv"),
            ("ai", "AI detected player box score.csv"),
            ("reviewed", "Complete reviewed shooting box score.csv"),
            ("official", "Official full-game box score - reference.csv"),
        ]:
            check(live["datasets"][key] == csvs[name], "Live app dataset " + key)
        check(
            live["summary"]["dribbles"] == counts["detected"]
            and live["summary"]["control_coverage"]
            == control["summary"]["live_view_control_coverage_pct"],
            "Live app current dribble/control summary",
        )
        check(
            bool(live.get("presentation_note"))
            and "six-minute" in live["presentation_note"],
            "Live app explains preserved video versus current table scope",
        )
        for file in live["files"]:
            if file["name"].endswith(".mp4"):
                request = urllib.request.Request(
                    url.rstrip("/")
                    + "/projects/france-canada/files/"
                    + urllib.parse.quote(file["name"]),
                    headers={"Range": "bytes=0-1023"},
                )
                with opener.open(request, timeout=15) as response:
                    check(
                        response.status == 206 and len(response.read()) == 1024,
                        "Video byte-range playback",
                    )
            else:
                with get(
                    "/projects/france-canada/files/"
                    + urllib.parse.quote(file["name"])
                    + "?download=1"
                ) as response:
                    check(
                        response.read() == (packet / file["name"]).read_bytes(),
                        "Live download matches file " + file["name"],
                    )

    video_info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_name,codec_type,width,height,r_frame_rate,nb_frames",
                "-of",
                "json",
                str(packet / "demo_share.mp4"),
            ],
            text=True,
        )
    )
    stream = next(s for s in video_info["streams"] if s["codec_type"] == "video")
    check(
        float(video_info["format"]["duration"]) == 300
        and (stream["width"], stream["height"], stream["nb_frames"])
        == (1920, 1080, "7500"),
        "Video: 300 seconds, 1920x1080, 7500 frames at 25 FPS",
    )
    if decode:
        result = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(packet / "demo_share.mp4"),
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        check(
            result.returncode == 0 and not result.stderr.strip(),
            "All video frames decode without errors",
        )
    return dict(
        checks_passed=len(checks),
        errors=errors,
        csv_files=len(csvs),
        word_reports=24,
        video=video_info,
        evaluation=evaluation,
        control=control["summary"],
        checks=checks,
        presentation_ready=not errors,
        complete_automatic_statistics_ready=False,
        automatic_accuracy_target_achieved=False,
        warnings=[
            "Preserved movie displays older control/dribble overlays; current app and CSVs are the new analysis.",
            "Movie's /06:02 timer and 16 FG + 2 FT footer describe its original six-minute render; delivered file and comparison cover five minutes (14 FG + 2 FT).",
            "Combined box score joins official full-game statistics with partial automatic five-minute dribbles; it is not an AI-only box score.",
            "5/16 fully correct automatic shooting events; no 90% accuracy claim. Non-shooting automatic totals and qualitative grades remain incomplete.",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--url")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decode-video", action="store_true")
    args = parser.parse_args()
    result = audit(
        Path(__file__).resolve().parents[1],
        args.packet.resolve(),
        args.url,
        args.decode_video,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                k: result[k]
                for k in [
                    "checks_passed",
                    "errors",
                    "csv_files",
                    "word_reports",
                    "presentation_ready",
                ]
            },
            indent=2,
        )
    )
    sys.exit(bool(result["errors"]))


if __name__ == "__main__":
    main()
