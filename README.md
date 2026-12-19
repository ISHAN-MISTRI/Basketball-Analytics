# Basketball Analytics — Film Room

A local basketball video review and analysis workspace: annotated playback, player box scores, event comparisons, scouting drafts and downloadable CSV/Word reports.

![Annotated France–Canada demonstration](docs/media/demo.gif)

The GIF shows the preserved **review-assisted** France–Canada presentation with approximate calibrated court/shot locations. It is not proof of fully automatic detection. [Full five-minute example](examples/france-canada/demo_share.mp4).

## Quick start: view the included demo

Requires **Git and Python 3.12**. No GPU, API key, FFmpeg or model download is needed to view the included results.

```bash
git clone https://github.com/ISHAN-MISTRI/Basketball-Analytics-.git
cd Basketball-Analytics-
python3.12 tools/setup_environment.py
.venv/bin/python -m basketball_ai --open-browser
```

On **Windows**, use:

```powershell
py -3.12 tools/setup_environment.py
.venv\Scripts\python.exe -m basketball_ai --open-browser
```

Then visit **http://127.0.0.1:8780/** in Chrome. Keep the terminal open. Subsequent launches: double-click **Start Film Room.cmd** on Windows, or run `sh start-film-room.sh` on macOS/Linux. Run `python tools/check_install.py` using the environment Python to check demo prerequisites.

## What is included

| Component | Purpose |
|---|---|
| Film room | Five-minute annotated sample, ball/player displays, approximate 2D court and seekable shot timeline |
| Player statistics | Separate automatic clip counts, reviewed clip shooting, official full-game reference and labelled combined view |
| Additional stats | Official full-game rebounds, assists, turnovers, steals, blocks and fouls; player/team context separate |
| AI comparison | Event-level matches, misses, unknown identities/outcomes and false proposals for the same clip interval |
| Scouting reports | 24 Word drafts with six sections and 4–5 sentences per section; unsupported judgments remain pending |
| Files and exports | CSVs, individual Word documents and generated download ZIPs; video separate |
| New analysis | Local upload/queue/inference pipeline after the additional setup below |

The bundled example runs directly from the checkout. Its download ZIPs are generated on first startup. Your uploaded videos, new results, logs, local configuration and model weights stay ignored by Git. Original client documents, correspondence and timesheets are excluded.

## Actual development results and limitations

- 18 automatic shot proposals; 14/16 reference attempts match by time, **5/16** have the correct player, result and shot value together. Four extra proposals and two missed attempts remain.
- 13 detected dribbles: ten player-attributed and three unattributed. Thirty possible bounces remain separate. Measured live-view control coverage is **32.1%**, not accuracy or team possession share.
- The saved presentation currently has an **85% simulated-demo coverage card**, explicitly labelled with its actual 32.1% measurement. This is a UI mock value and does not alter any predictions, tables or exports.
- Combined rows contain **official full-game** standard statistics and **partial automatic five-minute** dribbles. Official/reference values are not AI detections. Never evaluate a five-minute prediction against full-game totals.
- The preserved video has older embedded control counters and an original six-minute timer/footer. The actual file and current evaluation cover five minutes (14 field-goal attempts + two free throws). The app explains this beside the film.
- Complete automatic non-shooting stats, lineups/substitutions, qualitative grades and 90% accuracy are **not complete**. Other games require their own identity evidence, calibration and validation.

## Analyse your own video

[Full setup and troubleshooting](docs/installation.md). Run the minimal setup first, then use the new `.venv` Python for all package-install commands below. In brief:

1. Install **FFmpeg** (both `ffmpeg` and `ffprobe` on PATH).
2. Install a PyTorch build suitable for your OS/GPU using [PyTorch’s official installer](https://pytorch.org/get-started/locally/). CPU mode is supported by the code but is substantially slower; the tested inference hardware is a Windows NVIDIA GTX 1650 with 4 GB VRAM. Apple MPS inference is not implemented.
3. Install optional dependencies: `python tools/setup_environment.py --analysis` using Python 3.12.
4. Import your authorized model files: `.venv/bin/python tools/setup_models.py --source-dir /path/to/weights` (Windows: `.venv\Scripts\python.exe`). This verifies all SHA-256 values from [models/manifest.json](models/manifest.json).
5. Run `python tools/check_install.py --analysis` using the environment Python. Then start the app and choose **New analysis**.

**Custom detector weights are not included or automatically downloaded:** their redistribution provenance has not been established. A clone can view the bundled demo immediately after minimal installation, but new neural analysis requires those weights. No cloud API key is required.

A fresh upload does not automatically reproduce the saved demo’s reviewed names and court calibration. The generic profile needs a roster and supports light/dark teams; per-clip automatic 2D calibration is unfinished. The France–Canada profile only applies to its tested Q1 broadcast layout.

## Repository map

```text
src/basketball_ai/       Maintained tracking, evidence, statistics and local web server
assets/workspace/        Web app HTML, CSS and JavaScript
tools/                   Inference, evaluation, report export, setup and audit CLIs
tests/                   Unit/integration tests
examples/france-canada/  Self-contained saved demo, player CSVs and Word drafts
models/manifest.json     Model filenames, hashes, acquisition and licensing notes
config/                  Game-specific configuration
docs/                    Architecture, installation, audits and known limitations
legacy/basketball-ai-v2/ Historical prototype source; not the current entry point
data/, outputs/          Local inputs/results (Git-ignored)
```

Development history is preserved in [docs/archive/DEVELOPMENT_HISTORY.md](docs/archive/DEVELOPMENT_HISTORY.md); some historical commands refer to the original workstation’s archived folders. Use the root quick-start for this portable checkout.

## Tests

```bash
python tools/setup_environment.py --test
.venv/bin/python -m unittest discover -s tests -v
```

On Windows replace `.venv/bin/python` with `.venv\Scripts\python.exe`. Tests verify counting, scope boundaries, uncertainty, source isolation, HTTP downloads and portable-demo loading; passing software tests do not establish sports-event accuracy. CI checks Windows and Linux with Python 3.12.

## Data and licensing

Read [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before redistributing source, broadcast media or model weights. Third-party software retains its own licenses. This is a local development application, not a public multi-user service; it binds to loopback and includes local-origin and private-file guards.
