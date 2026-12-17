"""The portable packet must keep reviewed/reference data out of AI predictions."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from basketball_ai.stats import METRICS


class ReviewedExportTests(unittest.TestCase):
    def test_clip_boundary_sources_prediction_freeze_and_portable_archive(self):
        tools = Path(__file__).resolve().parents[1] / "tools"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            roster = [
                dict(player_id="FRA:2", name="A </script>", team="FRA", jersey="2")
            ]
            events = [
                dict(
                    id=str(i),
                    type="shot",
                    player_id="FRA:2",
                    video_time_s=t,
                    shot_value=value,
                    made=True,
                    status="accepted",
                    automatic=False,
                )
                for i, (t, value) in enumerate([(10, 2), (20, 1), (300, 3)])
            ]
            inputs = {
                "events": {"events": events},
                "roster": roster,
                "predictions": {"events": [events[0]]},
                "official-full-game": {
                    "scope": "full_game",
                    "players": {"FRA:2": {"PTS": 30}},
                },
            }
            arguments = []
            for key, value in inputs.items():
                path = root / (key + ".json")
                path.write_text(json.dumps(value), encoding="utf-8")
                arguments += ["--" + key, str(path)]
            prediction = (root / "predictions.json").read_bytes()
            packet = root / "packet"

            def run(name, *args):
                result = subprocess.run(
                    [sys.executable, str(tools / name), *args],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

            run("export_reviewed_clip.py", *arguments, "--output", str(packet))

            def rows(name):
                with (packet / name).open(encoding="utf-8-sig", newline="") as stream:
                    return list(csv.DictReader(stream))

            reviewed = rows("Complete reviewed shooting box score.csv")[0]
            self.assertEqual(
                (reviewed["PTS"], reviewed["FGA"], reviewed["FTA"]), ("3", "1", "1")
            )
            self.assertEqual(reviewed["AST"], "")
            self.assertEqual(len(rows("Every reviewed shot vs AI.csv")), 2)
            self.assertEqual(
                rows("Official full-game box score - reference.csv")[0]["PTS"], "30"
            )
            self.assertEqual((root / "predictions.json").read_bytes(), prediction)
            ai = {
                **roster[0],
                **dict.fromkeys(METRICS),
                "PTS": 2,
                "AI_detected_dribbles": 1,
            }
            with (packet / "AI detected player box score.csv").open(
                "w", newline="", encoding="utf-8-sig"
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=list(ai))
                writer.writeheader()
                writer.writerow(ai)
            summary = json.loads((packet / "review_export_manifest.json").read_text())[
                "summary"
            ]
            (packet / "evaluation.json").write_text(json.dumps({"summary": summary}))
            (packet / "meeting.html").write_text(
                "<h2>Review and files</h2><ul><li>old</li></ul>"
            )
            for _ in range(2):
                run(
                    "build_boxscore_view.py",
                    "--packet",
                    str(packet),
                    "--replace",
                    "--archive",
                )
            page = (packet / "boxscores.html").read_text(encoding="utf-8")
            payload = json.loads(
                page.split('<script id="data" type="application/json">')[1].split(
                    "</script>"
                )[0]
            )
            self.assertEqual(payload["rows"]["ai"][0]["PTS"], "2")
            self.assertEqual(payload["rows"]["reviewed"][0]["PTS"], "3")
            self.assertEqual(payload["rows"]["official"][0]["PTS"], "30")
            self.assertIn("SUBSTITUTIONS", payload["metrics"])
            self.assertNotIn("A </script>", page)
            self.assertEqual(
                (packet / "meeting.html").read_text().count('href="boxscores.html"'), 1
            )
            with zipfile.ZipFile(packet / "Data and reports.zip") as archive:
                self.assertIsNone(archive.testzip())
                self.assertIn("Complete reviewed shot events.csv", archive.namelist())
                self.assertIn("boxscores.html", archive.namelist())
