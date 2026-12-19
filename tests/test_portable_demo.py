import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from basketball_ai.workspace import Workspace


class PortableDemoTests(unittest.TestCase):
    def test_checkout_demo_loads_without_external_outputs_or_models(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary) / "repo"
            packet = repo / "examples/france-canada"
            packet.mkdir(parents=True)
            payload = {
                "roster": [
                    {
                        "player_id": "CAN:0",
                        "name": "Example",
                        "team": "CAN",
                        "jersey": "0",
                    }
                ],
                "reports": [],
                "datasets": {},
                "video": "demo_share.mp4",
            }
            (packet / "project.payload.json").write_text(json.dumps(payload))
            (packet / "Example.docx").write_bytes(b"word-example")
            (packet / "stats.csv").write_text("name,PTS\nExample,2\n")
            (packet / "demo_share.mp4").write_bytes(b"video-example")
            workspace = Workspace(repo)
            try:
                project = workspace.project("france-canada")
                self.assertEqual(project["roster"], payload["roster"])
                self.assertEqual(workspace.list_projects()[0]["status"], "ready")
                with ZipFile(packet / "All player Word reports.zip") as archive:
                    self.assertEqual(archive.read("Example.docx"), b"word-example")
                with ZipFile(packet / "Data and reports.zip") as archive:
                    self.assertIn("stats.csv", archive.namelist())
                    self.assertNotIn("demo_share.mp4", archive.namelist())
            finally:
                workspace.close()
