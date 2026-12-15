"""Publish a local, self-contained evaluation index; does not upload anything."""

import argparse, csv, html, json, shutil
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    results = json.loads((a.output / "evaluation/evaluation_summary.json").read_text())
    tracking = json.loads((a.output / "review_v2/tracking_summary.json").read_text())
    jerseys = json.loads((a.output / "jersey/jersey_summary.json").read_text())
    roster = json.loads((a.data / "roster.json").read_text())
    official = json.loads((a.data / "official_full_game.json").read_text())["players"]
    shutil.copyfile(
        a.data / "official_boxscore_transcription.csv",
        a.output / "evaluation/official_boxscore_reference.csv",
    )
    table = "".join(
        "<tr>"
        + "".join(
            "<td>" + html.escape(str(v)) + "</td>"
            for v in [
                r["team"],
                r["jersey"],
                r["name"],
                official[r["player_id"]]["PTS"],
                f"{official[r['player_id']]['FGM']}/{official[r['player_id']]['FGA']}",
                official[r["player_id"]]["REB"],
                official[r["player_id"]]["AST"],
                "Pending",
            ]
        )
        + "</tr>"
        for r in roster
    )
    shots = list(csv.DictReader((a.data / "q1_shot_reference.csv").open()))
    names = {r["player_id"]: r["name"] for r in roster}
    shot_rows = "".join(
        "<tr>"
        + "".join(
            "<td>" + html.escape(str(v)) + "</td>"
            for v in [
                r["game_clock"],
                r["team"],
                r["jersey"],
                names[r["team"] + ":" + r["jersey"]],
                r["description"],
                "Made" if r["made"] == "true" else "Missed",
                "Pending",
            ]
        )
        + "</tr>"
        for r in shots
    )
    content = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>France–Canada analysis review</title><style>
body{font:16px/1.55 system-ui,sans-serif;background:#f1f4f8;color:#17243a;margin:0}main{max-width:1150px;margin:32px auto;padding:0 20px}h1{font-size:32px;line-height:1.2}h2{margin-top:36px}header,section{background:white;padding:24px;border:1px solid #d7deea;border-radius:10px;margin-bottom:20px}.badge{display:inline-block;background:#fff1d5;padding:5px 10px;border-radius:4px}.cards{display:flex;gap:16px;flex-wrap:wrap}.card{flex:1;border:1px solid #d7deea;padding:16px;min-width:180px}.big{font-size:30px;font-weight:700}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px;border:1px solid #d7deea;text-align:left}th{background:#182d4b;color:white}tr:nth-child(even){background:#f1f5fa}.scroll{overflow:auto}a{color:#144fa4}video,img{width:100%;max-width:1100px}li{margin:8px 0}.muted{color:#536176}
</style><main><header><span class="badge">Development evaluation · review required</span><h1>France vs Canada</h1><p>Opening six-minute excerpt, Q1 10:00 to approximately 05:30. The full-game official result is Canada 76–97 France. This evaluation keeps excerpt evidence separate from full-game statistics.</p><p><a href="https://www.fiba.basketball/en/events/fiba-u17-basketball-world-cup-2026/games/132947-CAN-FRA#boxscore">Official box score</a> · <a href="https://www.fiba.basketball/en/events/fiba-u17-basketball-world-cup-2026/games/132947-CAN-FRA#playByPlay">Official play-by-play</a> · <a href="https://www.youtube.com/watch?v=LW87yF2KZ-U&t=648s">Source game video</a></p></header>
<section><h2>What the comparison establishes</h2><div class="cards"><div class="card"><div class="big">CAN 6 · FRA 13</div>Video-scoreboard total matches the official excerpt scoring.</div><div class="card"><div class="big">18 shot events</div>Official reference: 16 field-goal attempts and 2 free throws.</div><div class="card"><div class="big">38 proposals</div>Raw action proposals require review. They are not confirmed shot counts.</div></div><p><strong>Automatic player statistics are not yet validated.</strong> Missing AI values in the comparison files mean pending, not zero. Official totals are never copied into the AI column.</p><p>The scoreboard development audit inspected 18 observations. Twelve had a fully visible graphic, and all twelve were correctly read and temporally supported after the checks. This selected development sample is too small to claim general accuracy.</p></section>
<section><h2>Deliverables</h2><ul><li><a href="reports/France Canada - Scouting Reports.docx">Word scouting reports: Soliman, Yangala and Hamilton</a> — Michael’s layout, four sentences per section, reference-assisted evidence and explicit pending judgments.</li><li><a href="evaluation/AI_vs_official_excerpt.csv">AI vs official excerpt statistics</a> — same-interval reference values; unvalidated AI entries remain blank.</li><li><a href="evaluation/AI_vs_official_full_game.csv">Full-game comparison status</a> — the official reference is available; a full-game AI prediction is not.</li><li><a href="evaluation/official_boxscore_reference.csv">Official box-score transcription</a> — imported reference data, separately labelled.</li><li><a href="review_v2/review.html">Action-candidate evidence gallery</a> and <a href="review_v2/action_review.csv">review worksheet</a>.</li><li><a href="jersey/identity_proposals.json">Jersey and name hypotheses</a> — pending identity verification.</li></ul></section>
<section><h2>Video-only tracking baseline</h2><video controls preload="metadata" poster="review_v2/preview.jpg" src="review_v2/France Canada - AI baseline review.mp4"></video><p class="muted">362-second excerpt rendered at 6 sampled frames/second. Labels are local track IDs. Team colours are hypotheses; errors and switches remain. Court calibration and a top-down map have not been validated on this game.</p><p>Ball boxes occur in roughly 55% of sampled frames. This is detection coverage, not ball accuracy or continuous tracking. The improved camera-cut check reduced resets from 197 to 36; fewer resets do not prove correct identities.</p></section>
<section><h2>Official shot events within the excerpt</h2><p>Source: official Q1 play-by-play. These are reference labels, not AI-generated events. Game-clock labels may differ by a few seconds from the visual release. Distinct free throws need frame review because the clock is stopped.</p><div class="scroll"><table><thead><tr><th>Q1 clock</th><th>Team</th><th>#</th><th>Player</th><th>Official event</th><th>Outcome</th><th>AI attribution</th></tr></thead><tbody>SHOT_ROWS</tbody></table></div></section>
<section><h2>Full-game official reference</h2><p>The following numbers are from FIBA’s box score, not the six-minute excerpt. All player AI totals remain pending. The transcription passes player shooting arithmetic and team points checks.</p><div class="scroll"><table><thead><tr><th>Team</th><th>#</th><th>Player</th><th>PTS</th><th>FG</th><th>REB</th><th>AST</th><th>AI totals</th></tr></thead><tbody>PLAYER_ROWS</tbody></table></div></section>
<section><h2>What is feasible next</h2><ul><li><strong>Ready to calculate:</strong> percentages, points and efficiency once the underlying event ledger is complete and correct.</li><li><strong>Needs event and identity review:</strong> shots, rebounds, assists, turnovers, steals and blocks.</li><li><strong>Needs full lineup/official context:</strong> substitutions, fouls and plus/minus.</li><li><strong>Needs scout judgment:</strong> athletic grades, complete defensive evaluation and overall rating.</li></ul><p>The practical offer is a review-assisted scouting workflow: AI proposes an event, a reviewer confirms player and outcome, then the system compiles statistics and drafts the report with film evidence. Fully automatic end-to-end statistics have not been established.</p><p>No training is required for this baseline. Any fine-tuning should follow representative labelled failures and a separate held-out evaluation. The next work checkpoint is frame-level shot/identity review before increasing game coverage, within the agreed 10-hour round cap.</p></section></main></html>"""
    content = content.replace("SHOT_ROWS", shot_rows).replace("PLAYER_ROWS", table)
    content = content.replace(
        "38 proposals", f"{results['raw_action_proposals']} proposals"
    )
    content = content.replace(
        "18 shot events", f"{results['official_shot_events']} shot events"
    )
    content = content.replace(
        "roughly 55%", f"roughly {tracking['ball_detection_frame_fraction']:.0%}"
    )
    content = content.replace(
        "Jersey and name hypotheses</a>",
        f"Jersey and name hypotheses</a> ({jerseys['unique_player_hypotheses']} player hypotheses, not verified)",
    )
    (a.output / "France Canada - Review Summary.html").write_text(
        content, encoding="utf-8"
    )
    print(a.output / "France Canada - Review Summary.html")


if __name__ == "__main__":
    main()
