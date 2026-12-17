import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
import unittest
from unittest.mock import Mock, patch
import urllib.error
import urllib.request

from basketball_ai.workspace import Workspace, handler_for, save_json


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.repo = Path(self.temporary.name) / "repo"
        self.repo.mkdir()
        self.workspace = Workspace(self.repo)
        self.workspace.pool.submit = Mock()
        upload = self.workspace.uploads / ("a" * 16)
        upload.mkdir()
        save_json(
            upload / "upload.json",
            dict(duration_s=12, original_name="new.mp4", sha256="source-hash"),
        )

    def tearDown(self):
        self.workspace.close()
        self.temporary.cleanup()

    def payload(self, **extra):
        return dict(
            upload_id="a" * 16,
            name="Independent upload",
            profile="generic",
            light_team="USA",
            dark_team="LTU",
            duration_s=5,
            **extra,
        )

    def test_new_game_metadata_does_not_import_saved_stats(self):
        result = self.workspace.create_job(self.payload())
        project = self.workspace.project(result["id"])
        self.assertEqual(project["project"]["source_sha256"], "source-hash")
        self.assertNotIn("datasets", project)
        self.assertEqual(project["project"]["roster_count"], 0)
        self.workspace.pool.submit.assert_called_once()

    def test_duration_limit_duplicate_roster_and_path_guard(self):
        bad = self.payload()
        bad["duration_s"] = 301
        with self.assertRaises(ValueError):
            self.workspace.create_job(bad)
        bad = self.payload()
        bad["roster"] = [dict(team="USA", jersey="2", name="Player")] * 2
        with self.assertRaises(ValueError):
            self.workspace.create_job(bad)
        with self.assertRaises(ValueError):
            self.workspace.job_root("../../config")

    def test_interrupted_work_is_not_reported_as_complete_after_restart(self):
        record = self.workspace.create_job(self.payload())
        replacement = Workspace(self.repo)
        try:
            self.assertEqual(
                replacement.project(record["id"])["project"]["status"], "interrupted"
            )
        finally:
            replacement.close()

    def test_http_token_range_and_private_file_guards(self):
        job = self.workspace.create_job(self.payload())
        root = self.workspace.job_root(job["id"])
        (root / "sample.mp4").write_bytes(b"0123456789")
        (root / "Player report.docx").write_bytes(b"PK-word-report")
        server = ThreadingHTTPServer(("127.0.0.1", 0), lambda *args: None)
        server.RequestHandlerClass = handler_for(self.workspace, server.server_port)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            boot = json.load(opener.open(base + "/api/bootstrap"))
            self.assertEqual(boot["token"], self.workspace.token)
            from basketball_ai.workspace import serve

            with patch("basketball_ai.workspace.Workspace") as constructor:
                serve(self.repo, server.server_port)
                constructor.assert_not_called()
            request = urllib.request.Request(
                base + f"/projects/{job['id']}/files/sample.mp4",
                headers={"Range": "bytes=3-6"},
            )
            response = opener.open(request)
            self.assertEqual((response.status, response.read()), (206, b"3456"))
            self.assertIn(
                "Player report.docx",
                [f["name"] for f in self.workspace.files(job["id"])],
            )
            report = opener.open(
                base + f"/projects/{job['id']}/files/Player%20report.docx?download=1"
            )
            self.assertEqual(report.read(), b"PK-word-report")
            self.assertEqual(
                report.headers.get_content_type(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
            self.assertIn("attachment", report.headers["Content-Disposition"])
            self.assertNotIn("word_reports", self.workspace.project(job["id"]))
            for path in [
                f"/projects/{job['id']}/files/project.json",
                f"/projects/{job['id']}/files/%2e%2e%2fproject.json",
            ]:
                with self.assertRaises(urllib.error.HTTPError):
                    opener.open(base + path)
            with self.assertRaises(urllib.error.HTTPError) as caught:
                opener.open(
                    urllib.request.Request(
                        base + "/api/jobs",
                        data=b"{}",
                        headers={"Content-Type": "application/json"},
                    )
                )
            self.assertEqual(caught.exception.code, 403)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


class UncalibratedUploadTests(unittest.TestCase):
    def test_possession_supports_configured_teams_beyond_the_demo(self):
        from basketball_ai.ball_control import infer_possession

        samples = [
            dict(
                t=t,
                scene=0,
                mode="wide",
                players=[],
                ball=dict(point=[100, 100], status="detected"),
                contacts=[
                    dict(
                        track_id="track",
                        team="USA",
                        score=1,
                        source="neural_ball_handler_box",
                    )
                ],
            )
            for t in [0, 1 / 12, 2 / 12]
        ]
        result = infer_possession(samples, [], [])
        self.assertEqual(result[-1]["team"], "USA")
        self.assertEqual(result[-1]["status"], "supported")
        self.assertEqual(result[-1]["clock_state"], "clock_unknown")

    def test_no_roster_no_court_no_events_is_valid_not_an_invented_box_score(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frames = [
                dict(t=t, scene=0, mode="wide", players=[], rims=[])
                for t in [0, 1 / 12]
            ]
            values = {
                "tracks": dict(
                    frames=frames, identity_observations=[], identity_evidence="raw-ocr"
                ),
                "ball": dict(
                    frames=[
                        dict(t=f["t"], point=None, status="unknown") for f in frames
                    ]
                ),
                "court": dict(frames=[dict(t=f["t"], scene=0, H=None) for f in frames]),
                "scoreboard": [],
                "roster": [],
                "proposals": dict(
                    episodes=[],
                    reads_official_statistics=False,
                    reads_reviewed_events=False,
                ),
            }
            arguments = []
            for key, value in values.items():
                path = root / (key + ".json")
                save_json(path, value)
                arguments += ["--" + key, str(path)]
            detections = root / "detections.jsonl"
            detections.write_text(
                "\n".join(
                    json.dumps(dict(video_time_s=f["t"], entities=[])) for f in frames
                )
            )
            script = (
                Path(__file__).resolve().parents[1] / "tools/predict_video_shooting.py"
            )
            result = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    *arguments,
                    "--detections",
                    str(detections),
                    "--output",
                    str(root / "shots"),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            output = json.loads((root / "shots/predictions.json").read_text())
            self.assertEqual(output["events"], [])
            self.assertEqual(output["player_counts"], {})
