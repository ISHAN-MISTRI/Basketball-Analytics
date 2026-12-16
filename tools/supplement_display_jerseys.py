"""Supplement OCR display evidence near existing reviewed local identities only.

No new identity is hand assigned. This pass is review-assisted display context,
not autonomous jersey validation or a statistical attribution input.
"""

import argparse, hashlib, json
from pathlib import Path
from basketball_ai.jersey_labels import label_intervals


def supplement(observations, reviewed):
    rows = []
    for original in observations:
        r = dict(original)
        r.pop("existing_reviewed_identity_context", None)
        r.pop("existing_reviewed_identity_context", None)
        nearby = [
            d
            for d in reviewed
            if d["track_id"] == r["track_id"]
            and d["start_s"] - 2 <= r["t"] <= d["end_s"] + 2
        ]
        if (
            r["confidence"] >= 0.9
            and nearby
            and all(d["player_id"] == r["player_id"] for d in nearby)
        ):
            r["existing_reviewed_identity_context"] = True
        rows.append(r)
    return rows


def main():
    p = argparse.ArgumentParser()
    for k in ["observations", "reviewed", "existing-labels", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    d = json.loads(a.observations.read_text())
    reviewed = json.loads(a.reviewed.read_text())["decisions"]
    previous = json.loads(a.existing_labels.read_text())["decisions"]
    rows = supplement(d["observations"], reviewed)
    decisions = label_intervals(rows)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    result = {
        "observations": rows,
        "decisions": decisions,
        "display_only": True,
        "identity_context": "Existing reviewed intervals within two seconds on the same local track; neural OCR must agree",
        "manual_new_identities": False,
        "reads_official_statistics": False,
        "parents": {
            k: sha(getattr(a, k))
            for k in ["observations", "reviewed", "existing_labels"]
        },
    }
    (a.output / "jersey_labels.json").write_text(json.dumps(result, indent=2))
    (a.output / "protected_identities.json").write_text(
        json.dumps({"decisions": reviewed + previous}, indent=2)
    )
    print(
        json.dumps(
            {
                "context_supported_readings": sum(
                    bool(r.get("existing_reviewed_identity_context")) for r in rows
                ),
                "decisions": len(decisions),
                "can2_intervals": [
                    (r["start_s"], r["end_s"])
                    for r in decisions
                    if r["player_id"] == "CAN:2"
                ],
            }
        )
    )


if __name__ == "__main__":
    main()
