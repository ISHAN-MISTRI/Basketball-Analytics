"""Export before/after development metrics without claiming held-out accuracy."""

import argparse, csv, json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    for k in ["baseline", "current", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    before = json.loads(a.baseline.read_text())["summary"]
    after = json.loads(a.current.read_text())["summary"]
    assert (
        before["reference_attempts"] == after["reference_attempts"]
        and before["temporal_tolerance_s"] == after["temporal_tolerance_s"]
    )
    rows = []
    for label, key in [
        ("Predicted shots", "predicted_attempts"),
        ("Timing matched", "temporally_matched"),
        ("Unmatched predictions", "unmatched_predictions"),
        ("Missed reference attempts", "missed_reference_attempts"),
        ("Fully correct player/result/value", "fully_correct_events"),
        ("Timing precision", "attempt_temporal_precision"),
        ("Timing recall", "attempt_temporal_recall"),
    ]:
        scale = 100 if key.startswith("attempt_temporal") else 1
        rows.append(
            {
                "Metric": label,
                "Previous": round(before[key] * scale, 2),
                "Current": round(after[key] * scale, 2),
                "Unit": "percent" if scale == 100 else "events",
                "Scope": "Same excerpt development evaluation; not held-out accuracy",
            }
        )
    for label, key in [
        ("Shooter identity", "player_id"),
        ("Make or miss", "made"),
        ("Shot value", "shot_value"),
    ]:
        for status in ["correct", "wrong", "unknown"]:
            rows.append(
                {
                    "Metric": label + " - " + status,
                    "Previous": before[key][status],
                    "Current": after[key][status],
                    "Unit": "timing-matched events",
                    "Scope": "Same excerpt development evaluation; not held-out accuracy",
                }
            )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Progress rows:", len(rows))


if __name__ == "__main__":
    main()
