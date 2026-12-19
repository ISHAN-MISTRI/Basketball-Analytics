"""Local film workspace: durable uploads/jobs, bounded inference and safe media delivery."""

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import threading
from urllib.parse import unquote, urlsplit
import uuid

from .stats import METRICS
from .combined_boxscore import COMBINED_METRICS
from .demo_review import calculate_review


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def csv_rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def probe_video(path):
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height:format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode:
        raise ValueError(
            "This file could not be decoded as a video. Use MP4, MOV, MKV or WebM."
        )
    data = json.loads(result.stdout)
    if not data.get("streams"):
        raise ValueError("No video stream found")
    duration = float(data["format"]["duration"])
    if not 0 < duration < 24 * 3600:
        raise ValueError("Invalid video duration")
    return {"duration_s": duration, **data["streams"][0]}


class Workspace:
    def __init__(self, repo, storage=None):
        self.repo = Path(repo).resolve()
        self.storage = Path(storage or self.repo / "outputs/workspace").resolve()
        self.storage.mkdir(parents=True, exist_ok=True)
        self.uploads = self.storage / "uploads"
        self.uploads.mkdir(exist_ok=True)
        self.jobs = self.storage / "jobs"
        self.jobs.mkdir(exist_ok=True)
        legacy = self.repo.parent / "Friday Meeting - France Canada"
        bundled = self.repo / "examples/france-canada"
        self.packet = Path(
            os.environ.get("BASKETBALL_DEMO_DIR")
            or (legacy if legacy.is_dir() else bundled)
        ).resolve()
        from .demo_assets import ensure_downloads

        ensure_downloads(self.packet)
        self.token = secrets.token_urlsafe(32)
        self.lock = threading.RLock()
        self.pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="film-analysis"
        )
        self.processes = {}
        self.cancelled = set()
        for path in self.jobs.glob("*/project.json"):
            data = read_json(path)
            if data["status"] in {"queued", "running"}:
                data.update(
                    status="interrupted",
                    stage="Analysis stopped when the workspace closed",
                )
                save_json(path, data)

    def job_root(self, project_id):
        if not re.fullmatch(r"[a-f0-9]{16}", project_id):
            raise ValueError("Unknown project")
        path = self.jobs / project_id
        if not (path / "project.json").is_file():
            raise ValueError("Unknown project")
        return path

    def demo_record(self):
        if (
            not (self.packet / "manifest.json").exists()
            and not (self.packet / "project.payload.json").exists()
        ):
            return None
        return dict(
            id="france-canada",
            name="France vs Canada",
            status="ready",
            stage="Five-minute analysis",
            duration_s=300,
            profile="france-canada",
            kind="saved_checkpoint",
            source_label="Saved analysis + reviewed shooting",
            created_at="2026-12-17T06:36:00Z",
        )

    def list_projects(self):
        records = [read_json(path) for path in self.jobs.glob("*/project.json")]
        records = [record for record in records if not record.get("archived")]
        records.sort(key=lambda r: r["created_at"], reverse=True)
        demo = self.demo_record()
        return ([demo] if demo else []) + records

    def update(self, project_id, **fields):
        with self.lock:
            path = self.job_root(project_id) / "project.json"
            data = read_json(path)
            data.update(fields)
            save_json(path, data)
            return data

    def create_job(self, payload):
        upload_id = str(payload.get("upload_id", ""))
        if not re.fullmatch(r"[a-f0-9]{16}", upload_id):
            raise ValueError("Upload a video first")
        upload = self.uploads / upload_id
        meta = read_json(upload / "upload.json")
        start, duration = float(payload.get("start_s", 0)), float(
            payload.get("duration_s", 300)
        )
        if not 0 <= start < meta["duration_s"] or not 1 <= duration <= 300:
            raise ValueError(
                "Choose a valid start and a clip length from 1 to 300 seconds"
            )
        duration = min(duration, meta["duration_s"] - start)
        if duration < 1:
            raise ValueError("Less than one second remains at this start time")
        roster = payload.get("roster", [])
        if not isinstance(roster, list) or len(roster) > 60:
            raise ValueError("Roster must contain at most 60 players")
        light = str(payload.get("light_team", "CAN")).upper().strip()
        dark = str(payload.get("dark_team", "FRA")).upper().strip()
        if light == dark or any(
            not re.fullmatch(r"[A-Z0-9]{2,8}", t) for t in [light, dark]
        ):
            raise ValueError("Use two different team codes, each 2–8 letters/numbers")
        clean = []
        for person in roster:
            if not isinstance(person, dict):
                raise ValueError("Each roster row must be an object")
            team = str(person.get("team", "")).upper().strip()
            jersey = str(person.get("jersey", "")).strip()
            name = str(person.get("name", "")).strip()
            if (
                team not in [light, dark]
                or not re.fullmatch(r"\d{1,2}", jersey)
                or not 1 <= len(name) <= 100
            ):
                raise ValueError(
                    "Each roster row needs a configured team, jersey number and name"
                )
            clean.append(
                dict(player_id=f"{team}:{jersey}", name=name, team=team, jersey=jersey)
            )
        if len({p["player_id"] for p in clean}) != len(clean):
            raise ValueError("Duplicate team/jersey in roster")
        profile = payload.get("profile", "generic")
        if profile not in ["generic", "france-canada"]:
            raise ValueError("Unknown analysis profile")
        if profile == "france-canada" and (light, dark) != ("CAN", "FRA"):
            raise ValueError(
                "The France–Canada scoreboard profile needs CAN (light) and FRA (dark)"
            )
        if profile == "france-canada" and not clean:
            local = (
                self.repo / "outputs/france-canada/friday_clip_v2/inputs/roster.json"
            )
            clean = read_json(
                local
                if local.is_file()
                else self.repo / "examples/france-canada/roster.json"
            )
        with self.lock:
            if (
                sum(r["status"] in {"running", "queued"} for r in self.list_projects())
                >= 3
            ):
                raise ValueError(
                    "Three analyses are already queued. Wait for one to finish."
                )
            project_id = uuid.uuid4().hex[:16]
            root = self.jobs / project_id
            root.mkdir()
            record = dict(
                id=project_id,
                name=str(payload.get("name") or meta["original_name"])[:120],
                status="queued",
                stage="Waiting for the local GPU",
                progress=0,
                duration_s=round(duration, 3),
                start_s=start,
                upload_id=upload_id,
                profile=profile,
                light_team=light,
                dark_team=dark,
                roster_count=len(clean),
                source_sha256=meta["sha256"],
                created_at=datetime.now(timezone.utc).isoformat(),
                kind="uploaded_video",
                source_label="New video analysis",
            )
            save_json(root / "roster.json", clean)
            save_json(root / "project.json", record)
            self.pool.submit(self.run_job, project_id)
        return record

    def run_job(self, project_id):
        root = self.job_root(project_id)
        if project_id in self.cancelled:
            return
        record = self.update(
            project_id, status="running", stage="Preparing video", progress=1
        )
        upload = self.uploads / record["upload_id"]
        command = [
            sys.executable,
            "-u",
            str(self.repo / "tools/analyze_upload.py"),
            "--video",
            str(upload / "source.video"),
            "--project",
            str(root),
            "--repo",
            str(self.repo),
        ]
        try:
            with (root / "analysis.log").open("w", encoding="utf-8") as log:
                process = subprocess.Popen(
                    command,
                    cwd=self.repo,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                with self.lock:
                    self.processes[project_id] = process
                    if project_id in self.cancelled:
                        process.terminate()
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    if line.startswith("WORKSPACE_PROGRESS "):
                        fields = json.loads(line.split(" ", 1)[1])
                        self.update(project_id, **fields)
                code = process.wait()
            if project_id in self.cancelled:
                self.update(project_id, status="cancelled", stage="Analysis cancelled")
            elif code:
                self.update(
                    project_id,
                    status="failed",
                    stage="Analysis stopped",
                    error="The local worker failed. Open the job log for details.",
                )
            else:
                self.update(
                    project_id, status="ready", stage="Analysis ready", progress=100
                )
        except Exception as error:
            self.update(
                project_id,
                status="failed",
                stage="Analysis stopped",
                error=str(error)[:300],
            )
        finally:
            with self.lock:
                self.processes.pop(project_id, None)

    def cancel(self, project_id):
        self.job_root(project_id)
        with self.lock:
            self.cancelled.add(project_id)
            process = self.processes.get(project_id)
            if process and process.poll() is None:
                process.terminate()
            return self.update(
                project_id, status="cancelled", stage="Analysis cancelled"
            )

    def project(self, project_id):
        if project_id != "france-canada":
            root = self.job_root(project_id)
            result = (
                read_json(root / "results.json")
                if (root / "results.json").exists()
                else {}
            )
            return {
                **result,
                "project": read_json(root / "project.json"),
                "files": self.files(project_id),
                "metrics": list(METRICS) + ["DRIBBLES", "SUBSTITUTIONS"],
            }
        record = self.demo_record()
        if not record:
            raise ValueError("Saved project is unavailable")
        root = self.packet
        if (root / "project.payload.json").is_file():
            return {
                **read_json(root / "project.payload.json"),
                "project": record,
                "files": self.files(project_id),
            }
        manifest = read_json(root / "manifest.json")
        state = read_json(root / "demo_state.json")
        resume = read_json(self.repo / "outputs/france-canada/round_state.json")[
            "resume_checkpoint"
        ]
        shots = read_json(
            self.repo
            / "outputs/france-canada"
            / resume["selected_shots"]
            / "predictions.json"
        )
        control = read_json(
            self.repo
            / "outputs/france-canada"
            / resume["selected_control"]
            / "possession_dribbles.json"
        )
        return dict(
            project=record,
            metrics=list(METRICS) + ["DRIBBLES", "SUBSTITUTIONS"],
            summary=dict(
                shots=len(shots["events"]),
                reviewed_shots=state["reference_shot_count"],
                named_shots=sum(bool(e.get("player_id")) for e in shots["events"]),
                dribbles=manifest["detected_dribbles"],
                named_dribbles=manifest["automatically_attributed_dribbles"],
                control_coverage=control["summary"]["live_view_control_coverage_pct"],
            ),
            evaluation=read_json(root / "evaluation.json")["summary"],
            comparison=csv_rows(root / "Every reviewed shot vs AI.csv"),
            datasets={
                "combined": csv_rows(
                    root / "All player stats - combined box score.csv"
                ),
                "ai": csv_rows(root / "AI detected player box score.csv"),
                "reviewed": csv_rows(root / "Complete reviewed shooting box score.csv"),
                "official": csv_rows(
                    root / "Official full-game box score - reference.csv"
                ),
            },
            combined_metrics=COMBINED_METRICS,
            combined_boxscore=(
                read_json(root / "combined_boxscore_manifest.json")
                if (root / "combined_boxscore_manifest.json").exists()
                else {}
            ),
            additional_stats=dict(
                source="official_reference_transcription",
                scope="full_game",
                players=csv_rows(
                    root / "Official player additional stats - full game.csv"
                ),
                teams=csv_rows(root / "Official team additional stats - full game.csv"),
                clip_counts_verified=False,
            ),
            events={
                "ai": shots["events"],
                "reviewed": read_json(root / "reference_events.json")["events"],
            },
            roster=state["roster"],
            reports=csv_rows(
                root / "Player scouting reports - narrative.csv"
                if (root / "Player scouting reports - narrative.csv").is_file()
                else root / "Player scouting evidence - drafts.csv"
            ),
            word_reports=(
                read_json(root / "word_reports_manifest.json")
                if (root / "word_reports_manifest.json").is_file()
                else {}
            ),
            control=control["summary"],
            video="demo_share.mp4",
            video_source="Accepted reviewed presentation; new automatic results are in the AI table",
            presentation_note=(
                "The preserved movie shows an earlier analysis: its possession/dribble counters differ from the current tables. "
                "Its /06:02 timer and 16 FG + 2 FT footer refer to the original six-minute render. "
                "This file and the current comparison cover 05:00: 14 reviewed field-goal attempts + 2 free throws. "
                "Use the current tables and CSVs for the latest counts; the film, names and court are preserved."
            ),
            files=self.files(project_id),
            limitations=[
                "Automatic totals are incomplete; timing matches alone do not establish correct player statistics.",
                "Automatic clip rebounds, assists, turnovers, steals, blocks, fouls and lineups remain unvalidated. Full-game reference counts are in Additional stats.",
                "The official box score covers the full game, not only this five-minute clip.",
            ],
        )

    def root_for(self, project_id):
        return (
            self.packet if project_id == "france-canada" else self.job_root(project_id)
        )

    def files(self, project_id):
        return [
            dict(name=p.name, bytes=p.stat().st_size)
            for p in sorted(self.root_for(project_id).iterdir())
            if p.is_file()
            and p.name not in {"clip.mp4", "annotated_silent.mp4"}
            and p.suffix.lower()
            in {".csv", ".zip", ".mp4", ".html", ".md", ".txt", ".docx"}
            and p.name != "analysis.log"
        ]

    def review(self, project_id, payload):
        project = self.project(project_id)
        result = calculate_review(
            project["roster"], payload, project["project"]["duration_s"]
        )
        root = self.root_for(project_id) / "workspace_reviews"
        root.mkdir(exist_ok=True)
        key = uuid.uuid4().hex[:12]
        save_json(root / f"{key}.json", result)
        write_rows(
            self.root_for(project_id) / "Reviewed workspace box score.csv",
            result["players"],
        )
        return result

    def close(self):
        with self.lock:
            for project_id, process in self.processes.items():
                self.cancelled.add(project_id)
                if process.poll() is None:
                    process.terminate()
        self.pool.shutdown(wait=False, cancel_futures=True)


def handler_for(workspace, port):
    assets = workspace.repo / "assets/workspace"

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def valid_host(self):
            return self.headers.get("Host") in {
                f"127.0.0.1:{port}",
                f"localhost:{port}",
            }

        def json_reply(self, data, code=200):
            body = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def send_file(self, path, download=False):
            if not path.is_file():
                self.json_reply({"error": "File not found"}, 404)
                return
            size = path.stat().st_size
            lo, hi, code = 0, size - 1, 200
            requested = self.headers.get("Range")
            if requested:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
                if not match or not any(match.groups()):
                    self.json_reply({"error": "Invalid byte range"}, 416)
                    return
                a, b = match.groups()
                lo, hi = (
                    (int(a), min(int(b), size - 1) if b else size - 1)
                    if a
                    else (max(0, size - int(b)), size - 1)
                )
                if lo > hi or lo >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                code = 206
            self.send_response(code)
            self.send_header(
                "Content-Type",
                mimetypes.guess_type(path.name)[0] or "application/octet-stream",
            )
            self.send_header("Content-Length", str(max(0, hi - lo + 1)))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("X-Content-Type-Options", "nosniff")
            if code == 206:
                self.send_header("Content-Range", f"bytes {lo}-{hi}/{size}")
            if download:
                from urllib.parse import quote

                self.send_header(
                    "Content-Disposition",
                    "attachment; filename*=UTF-8''" + quote(path.name),
                )
            self.end_headers()
            try:
                with path.open("rb") as stream:
                    stream.seek(lo)
                    remaining = hi - lo + 1
                    while remaining > 0:
                        data = stream.read(min(1024 * 1024, remaining))
                        if not data:
                            break
                        self.wfile.write(data)
                        remaining -= len(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if not self.valid_host():
                self.json_reply({"error": "Local workspace only"}, 403)
                return
            route = unquote(urlsplit(self.path).path)
            try:
                if route == "/api/bootstrap":
                    self.json_reply(
                        dict(
                            token=workspace.token,
                            projects=workspace.list_projects(),
                            local_only=True,
                        )
                    )
                    return
                if route == "/api/projects":
                    self.json_reply(workspace.list_projects())
                    return
                match = re.fullmatch(r"/api/projects/([a-z0-9-]+)", route)
                if match:
                    self.json_reply(workspace.project(match[1]))
                    return
                match = re.fullmatch(r"/api/projects/([a-z0-9-]+)/log", route)
                if match:
                    path = workspace.job_root(match[1]) / "analysis.log"
                    self.json_reply(
                        {
                            "lines": (
                                path.read_text(
                                    encoding="utf-8", errors="replace"
                                ).splitlines()[-35:]
                                if path.exists()
                                else []
                            )
                        }
                    )
                    return
                match = re.fullmatch(r"/projects/([a-z0-9-]+)/files/([^/]+)", route)
                if match:
                    root = workspace.root_for(match[1])
                    path = (root / match[2]).resolve()
                    if path.parent != root.resolve() or path.suffix.lower() not in {
                        ".mp4",
                        ".csv",
                        ".json",
                        ".zip",
                        ".md",
                        ".txt",
                        ".html",
                        ".docx",
                    }:
                        raise ValueError("File not available")
                    if path.name in {"project.json", "roster.json", "analysis.log"}:
                        raise ValueError("File not available")
                    self.send_file(path, download="download=1" in self.path)
                    return
                name = "index.html" if route == "/" else route.lstrip("/")
                if name not in {"index.html", "app.css", "app.js"}:
                    self.json_reply({"error": "Not found"}, 404)
                    return
                self.send_file(assets / name)
            except (ValueError, FileNotFoundError, KeyError) as error:
                self.json_reply({"error": str(error)}, 404)

        def do_POST(self):
            origin = self.headers.get("Origin")
            if (
                not self.valid_host()
                or self.headers.get("X-Workspace-Token") != workspace.token
                or (
                    origin
                    and origin
                    not in {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
                )
            ):
                self.json_reply(
                    {"error": "Open this workspace locally to make changes"}, 403
                )
                return
            try:
                route = urlsplit(self.path).path
                length = int(self.headers.get("Content-Length", "0"))
                if route == "/api/uploads":
                    if not 1 <= length <= 2 * 1024**3:
                        raise ValueError("Choose a video smaller than 2 GB")
                    if shutil.disk_usage(workspace.storage).free < length + 1024**3:
                        raise ValueError(
                            "At least 1 GB free space is needed after the upload"
                        )
                    key = uuid.uuid4().hex[:16]
                    root = workspace.uploads / key
                    root.mkdir()
                    digest = hashlib.sha256()
                    remaining = length
                    self.connection.settimeout(120)
                    with (root / "source.video").open("xb") as stream:
                        while remaining:
                            chunk = self.rfile.read(min(1024 * 1024, remaining))
                            if not chunk:
                                raise ValueError("Upload was interrupted")
                            stream.write(chunk)
                            digest.update(chunk)
                            remaining -= len(chunk)
                    meta = probe_video(root / "source.video")
                    meta.update(
                        id=key,
                        sha256=digest.hexdigest(),
                        original_name=Path(
                            unquote(self.headers.get("X-Filename", "Uploaded video"))
                        ).name[:180],
                        bytes=length,
                    )
                    save_json(root / "upload.json", meta)
                    self.json_reply(meta, 201)
                    return
                if not 1 <= length <= 200000:
                    raise ValueError("Invalid request size")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("Request must be an object")
                if route == "/api/jobs":
                    self.json_reply(workspace.create_job(payload), 202)
                    return
                match = re.fullmatch(
                    r"/api/projects/([a-z0-9-]+)/(cancel|review)", route
                )
                if match:
                    self.json_reply(
                        workspace.cancel(match[1])
                        if match[2] == "cancel"
                        else workspace.review(match[1], payload)
                    )
                    return
                self.json_reply({"error": "Not found"}, 404)
            except (
                ValueError,
                KeyError,
                FileNotFoundError,
                subprocess.TimeoutExpired,
            ) as error:
                self.json_reply({"error": str(error)}, 400)

    return Handler


def open_chrome(url):
    candidates = [
        shutil.which("chrome"),
        str(
            Path(os.environ.get("PROGRAMFILES", "C:/Program Files"))
            / "Google/Chrome/Application/chrome.exe"
        ),
        str(
            Path(os.environ.get("LOCALAPPDATA", ""))
            / "Google/Chrome/Application/chrome.exe"
        ),
    ]
    chrome = next((path for path in candidates if path and Path(path).is_file()), None)
    if chrome:
        subprocess.Popen(
            [chrome, url], creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
    else:
        print("Open this address in Chrome: " + url, flush=True)


def serve(repo, port=8780, open_browser=False):
    import urllib.request

    url = f"http://127.0.0.1:{port}"
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        existing = json.load(opener.open(url + "/api/bootstrap", timeout=2))
        if existing.get("local_only") and isinstance(existing.get("projects"), list):
            print("Basketball Film Room is already running: " + url, flush=True)
            if open_browser:
                open_chrome(url)
            return
    except (OSError, ValueError):
        pass
    # Bind before recovery: a second launcher must not mark a live job interrupted.
    server = ThreadingHTTPServer(("127.0.0.1", port), BaseHTTPRequestHandler)
    workspace = Workspace(repo)
    server.RequestHandlerClass = handler_for(workspace, port)
    print(f"Basketball Film Room: http://127.0.0.1:{port}", flush=True)
    if open_browser:
        open_chrome(f"http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    finally:
        server.server_close()
        workspace.close()
