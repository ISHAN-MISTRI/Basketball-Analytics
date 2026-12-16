"""Local clip reviewer; served files and exports stay inside the demo directory."""

import argparse, csv, json, uuid
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from basketball_ai.demo_review import calculate_review


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--demo", type=Path, required=True)
    p.add_argument("--port", type=int, default=8776)
    a = p.parse_args()
    root = a.demo.resolve()
    state = json.loads((root / "demo_state.json").read_text())

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kw):
            super().__init__(*args, directory=str(root), **kw)

        def do_GET(self):
            if self.path == "/api/state":
                self.reply(state)
                return
            super().do_GET()

        def reply(self, obj, code=200):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            if self.path != "/api/calculate":
                self.reply({"error": "Unknown endpoint"}, 404)
                return
            origin = self.headers.get("Origin")
            if origin and origin not in [
                f"http://127.0.0.1:{a.port}",
                f"http://localhost:{a.port}",
            ]:
                self.reply({"error": "Origin rejected"}, 403)
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 1000000:
                    raise ValueError("Invalid request size")
                payload = json.loads(self.rfile.read(n))
                result = calculate_review(
                    state["roster"], payload, state["scope"]["end_s"]
                )
                exports = root / "exports"
                exports.mkdir(exist_ok=True)
                run = uuid.uuid4().hex[:12]
                (exports / f"{run}-review.json").write_text(
                    json.dumps(result, indent=2)
                )
                with (exports / f"{run}-box-score.csv").open(
                    "w", newline="", encoding="utf-8-sig"
                ) as f:
                    w = csv.DictWriter(f, fieldnames=list(result["players"][0]))
                    w.writeheader()
                    w.writerows(result["players"])
                notes = result["notes"]
                sections = [
                    "Body/athleticism",
                    "Shooting",
                    "Position offense",
                    "Defense/rebounding",
                    "Miscellaneous",
                    "Overall rating",
                ]
                with (exports / f"{run}-scouting.csv").open(
                    "w", newline="", encoding="utf-8-sig"
                ) as f:
                    w = csv.DictWriter(
                        f, fieldnames=["player_id", "name"] + sections + ["source"]
                    )
                    w.writeheader()
                    for person in state["roster"]:
                        note = notes.get(person["player_id"], {})
                        w.writerow(
                            {
                                "player_id": person["player_id"],
                                "name": person["name"],
                                **{
                                    k: str(note.get(k, "Not enough observed evidence"))[
                                        :3000
                                    ]
                                    for k in sections
                                },
                                "source": "human_review",
                            }
                        )
                self.reply(
                    {
                        "result": result,
                        "csv": f"exports/{run}-box-score.csv",
                        "ledger": f"exports/{run}-review.json",
                        "scouting": f"exports/{run}-scouting.csv",
                    }
                )
            except (ValueError, KeyError, TypeError) as e:
                self.reply({"error": str(e)}, 400)

    class LocalServer(ThreadingHTTPServer):
        allow_reuse_address = False

    server = LocalServer(("127.0.0.1", a.port), Handler)
    print(f"Clip review available at http://127.0.0.1:{a.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
