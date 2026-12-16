"""Read the frozen prediction file, then compare. Never repair predictions."""

import argparse, csv, hashlib, html, json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from basketball_ai.stats import aggregate_events


def evaluate(events, reference, tolerance=3.0):
    matrix = np.full((len(events), len(reference)), 1e6)
    for i, p in enumerate(events):
        for j, r in enumerate(reference):
            delta = abs(p["video_time_s"] - r["video_time_s"])
            if delta <= tolerance:
                matrix[i, j] = delta
    matched = []
    if matrix.size:
        ii, jj = linear_sum_assignment(matrix)
        matched = [(int(i), int(j)) for i, j in zip(ii, jj) if matrix[i, j] < 1e6]
    pi = {i for i, j in matched}
    ri = {j for i, j in matched}
    rows = []

    def row(p, r, status):
        out = {
            "status": status,
            "prediction_id": p["id"] if p else None,
            "AI_video_time_s": p["video_time_s"] if p else None,
            "reference_video_time_s": r["video_time_s"] if r else None,
            "reference_game_clock": r.get("game_clock_official") if r else None,
            "AI_player_id": p.get("player_id") if p else None,
            "reference_player_id": r.get("player_id") if r else None,
            "AI_made": p.get("made") if p else None,
            "reference_made": r.get("made") if r else None,
            "AI_shot_value": p.get("shot_value") if p else None,
            "reference_shot_value": r.get("shot_value") if r else None,
        }
        for key in ["player_id", "made", "shot_value"]:
            out[key + "_check"] = (
                "unknown"
                if not p or p.get(key) is None
                else (
                    "no_reference_match"
                    if not r
                    else "correct" if p[key] == r[key] else "wrong"
                )
            )
        return out

    for i, j in matched:
        rows.append(row(events[i], reference[j], "temporally_matched"))
    for i, p in enumerate(events):
        if i not in pi:
            rows.append(row(p, None, "unmatched_AI_prediction"))
    for j, r in enumerate(reference):
        if j not in ri:
            rows.append(row(None, r, "missed_reference_attempt"))
    matches = [r for r in rows if r["status"] == "temporally_matched"]
    summary = {
        "predicted_attempts": len(events),
        "reference_attempts": len(reference),
        "temporally_matched": len(matched),
        "unmatched_predictions": len(events) - len(matched),
        "missed_reference_attempts": len(reference) - len(matched),
        "temporal_tolerance_s": tolerance,
        "attempt_temporal_precision": len(matched) / len(events) if events else None,
        "attempt_temporal_recall": len(matched) / len(reference) if reference else None,
        "warning": "Temporal matching does not certify a shot, shooter, outcome or value. Development sample, not held-out accuracy.",
    }
    for key in ["player_id", "made", "shot_value"]:
        summary[key] = {
            "correct": sum(r[key + "_check"] == "correct" for r in matches),
            "wrong": sum(r[key + "_check"] == "wrong" for r in matches),
            "unknown": sum(r[key + "_check"] == "unknown" for r in matches),
        }
    summary["fully_correct_events"] = sum(
        all(r[k + "_check"] == "correct" for k in ["player_id", "made", "shot_value"])
        for r in matches
    )
    return rows, summary


def main():
    p = argparse.ArgumentParser()
    for k in ["predictions", "reference", "official-excerpt", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    before = hashlib.sha256(a.predictions.read_bytes()).hexdigest()
    pred = json.loads(a.predictions.read_text())
    ref = json.loads(a.reference.read_text())["events"]
    official = json.loads(a.official_excerpt.read_text())
    expected = aggregate_events(official)["players"]
    # Ground-truth timestamp annotations must describe the same official events.
    assert aggregate_events(ref)["players"] == expected
    rows, summary = evaluate(pred["events"], ref)
    summary["prediction_sha256"] = before
    summary["reference_timing"] = (
        "Previously reviewed film timestamps; player/outcome/value checked against official same-interval play-by-play"
    )
    summary["prediction_reference_separation"] = (
        "Prediction frozen before evaluator reads reference; evaluator does not write prediction files"
    )
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / "Shot Detection Errors.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    stats = []
    for pid, got in pred["player_counts"].items():
        actual = expected.get(pid, {})
        entry = {k: got[k] for k in ["team", "jersey", "name"]}
        entry["AI_detected_attempts"] = got["detected_attempts"]
        entry["AI_unknown_outcomes"] = got["unknown_outcomes"]
        entry["AI_unknown_shot_types"] = got["unknown_shot_types"]
        for k in ["PTS", "FGM", "FGA", "2PM", "2PA", "3PM", "3PA", "FTM", "FTA"]:
            entry["AI_detected_" + k] = got[k]
            entry["official_excerpt_" + k] = actual.get(k, 0)
            entry["difference_" + k] = got[k] - actual.get(k, 0)
        entry["scope"] = "Opening 362s only; not full-game box score"
        entry["interpretation"] = (
            "Partial automatic detected counts; unresolved and missed events not filled from official data"
        )
        stats.append(entry)
    with (a.output / "AI vs Official Player Stats.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)
    (a.output / "evaluation.json").write_text(
        json.dumps(
            {"summary": summary, "events": rows, "player_comparison": stats}, indent=2
        )
    )

    def table(items):
        keys = list(items[0])
        return (
            "<table><thead><tr>"
            + "".join("<th>" + html.escape(k) + "</th>" for k in keys)
            + "</tr></thead><tbody>"
            + "".join(
                "<tr>"
                + "".join(
                    "<td>"
                    + html.escape(str(r[k]) if r[k] is not None else "unresolved")
                    + "</td>"
                    for k in keys
                )
                + "</tr>"
                for r in items
            )
            + "</tbody></table>"
        )

    doc = (
        '<!doctype html><meta charset="utf-8"><title>France Canada — Automatic AI audit</title><style>body{font:16px Segoe UI;background:#0b1320;color:#ecf2f8;padding:30px}table{border-collapse:collapse;margin:25px 0;font-size:14px}td,th{border:1px solid #45596c;padding:9px}th{background:#182b40}p{max-width:1000px;line-height:1.5}pre{white-space:pre-wrap}</style><h1>France vs Canada — automatic prediction audit</h1><p>The AI event list was frozen before this comparison. Official scoring data supplies comparison labels only. Model predictions have not been corrected to match them. These are partial detected counts, not reliable complete player totals. Missing identity or outcome remains unresolved. The timing check uses a three-second tolerance and is not a complete event-accuracy score.</p><h2>Measured results</h2><pre>'
        + html.escape(json.dumps(summary, indent=2))
        + "</pre><h2>Every match, error and missed attempt</h2>"
        + table(rows)
        + "<h2>Player shooting comparison</h2>"
        + table(stats)
        + "<h2>Remaining limits</h2><p>Foot positions use manually calibrated court geometry. Names come from automatic jersey OCR plus roster lookup. Other player statistics remain pending. This excerpt has already been used for development; a separate labelled segment is required for a held-out evaluation.</p>"
    )
    (a.output / "France Canada - Automatic Audit.html").write_text(
        doc, encoding="utf-8"
    )
    assert hashlib.sha256(a.predictions.read_bytes()).hexdigest() == before
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
