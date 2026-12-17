"""Portable box-score viewer with explicit data sources and time scopes."""

import argparse
import csv
import html
import json
import re
import zipfile
from pathlib import Path
from urllib.parse import quote

from basketball_ai.model import sha256
from basketball_ai.stats import METRICS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument(
        "--archive",
        action="store_true",
        help="Refresh the portable data/page ZIP after building the viewer",
    )
    a = parser.parse_args()
    files = {
        "ai": "AI detected player box score.csv",
        "reviewed": "Complete reviewed shooting box score.csv",
        "official": "Official full-game box score - reference.csv",
    }
    rows = {}
    for key, name in files.items():
        with (a.packet / name).open(encoding="utf-8-sig") as f:
            rows[key] = list(csv.DictReader(f))
        if len({r["player_id"] for r in rows[key]}) != len(rows[key]):
            raise ValueError("Duplicate player IDs")
    ids = {r["player_id"] for r in rows["ai"]}
    if any({r["player_id"] for r in data} != ids for data in rows.values()):
        raise ValueError("Roster mismatch")
    for r in rows["ai"]:
        r["DRIBBLES"] = r.get("AI_detected_dribbles")
    payload = dict(
        rows=rows,
        files=files,
        metrics=list(METRICS) + ["DRIBBLES", "SUBSTITUTIONS"],
        evaluation=json.loads((a.packet / "evaluation.json").read_text())["summary"],
    )
    asset = Path(__file__).resolve().parents[1] / "assets/boxscore_view.html"
    page_html = asset.read_text(encoding="utf-8").replace(
        "__DATA_JSON__", json.dumps(payload).replace("<", "\\u003c")
    )
    target = a.packet / "boxscores.html"
    with target.open("w" if a.replace else "x", encoding="utf-8") as f:
        f.write(page_html)
    (a.packet / "boxscore_view_manifest.json").write_text(
        json.dumps(
            dict(
                roster_rows=len(ids),
                source_sha256={
                    key: sha256(a.packet / name) for key, name in files.items()
                },
                reviewed_source_is_not_AI=True,
                full_game_scope_separate=True,
            ),
            indent=2,
        )
    )
    page = a.packet / "meeting.html"
    text = page.read_text(encoding="utf-8")
    if 'href="boxscores.html"' not in text:
        text = text.replace(
            "<h2>Review and files</h2>",
            '<h2>Review and files</h2><p><a href="boxscores.html">Open player box-score viewer and same-clip comparison</a></p>',
        )
    links = "".join(
        f'<li><a href="{quote(path.name)}">{html.escape(path.name)}</a></li>'
        for path in sorted(a.packet.iterdir())
        if path.is_file() and path.suffix in {".csv", ".md", ".zip", ".docx"}
    )
    text = re.sub(r"<ul>.*?</ul>", "<ul>" + links + "</ul>", text, count=1, flags=re.S)
    page.write_text(text, encoding="utf-8")
    if a.archive:
        with zipfile.ZipFile(
            a.packet / "Data and reports.zip", "w", zipfile.ZIP_DEFLATED
        ) as archive:
            for path in sorted(a.packet.iterdir()):
                if path.is_file() and path.suffix in {
                    ".csv",
                    ".json",
                    ".md",
                    ".txt",
                    ".html",
                    ".docx",
                }:
                    archive.write(path, path.name)
    print(target)


if __name__ == "__main__":
    main()
