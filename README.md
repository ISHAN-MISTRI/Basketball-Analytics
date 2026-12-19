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

## Full analysis on another computer — one installer

1. Clone this repository and install **Python 3.12**.
2. Copy the private **Basketball-AI-models.zip** file into the cloned repository folder.
3. On Windows, double-click **Setup Full Analysis.cmd**. When it finishes, open **Start Film Room.cmd**.

The installer imports and hash-checks all four weights, creates `.venv`, installs a matched PyTorch/torchvision pair, the analysis/report dependencies and packaged FFmpeg, then checks readiness. It chooses the validated NVIDIA CUDA stack where supported, otherwise CPU. A separate FFmpeg/ffprobe installation, API key, training run or manual model-folder arrangement is not required for the main upload pipeline.

Terminal equivalent:

```powershell
py -3.12 tools/setup_full_analysis.py
```

macOS/Linux:

```bash
python3.12 tools/setup_full_analysis.py
sh start-film-room.sh
```

To keep the ZIP elsewhere, pass `--models /path/to/Basketball-AI-models.zip`. To explicitly use CPU, add `--device cpu`. `--plan` prints the setup steps without installing anything. The first installation downloads several hundred MB of dependencies and needs an internet connection; normal inference uses local weights.

**The private model ZIP is transferred separately, not committed to GitHub.** It contains the custom detector, pose weights and two OCR weights. On the original working machine, create it with `python tools/setup_models.py --export outputs/model-transfer/Basketball-AI-models.zip`. The manifest pins the expected hashes. Missing or modified weights cause setup to stop; it never replaces them with another model silently. See [installation, GPU support and troubleshooting](docs/installation.md).

This installs the current inference pipeline. It does not complete the unfinished stat detectors or establish 90% accuracy. A new upload still needs its own roster and calibration/review; the saved demo’s reviewed information is never copied into unrelated footage. Start with a short clip after setup. CPU is slower; Apple/AMD GPU acceleration is not implemented. Newer NVIDIA architectures outside the validated CUDA 12.6 stack default to CPU; driver installation is not automated.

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
