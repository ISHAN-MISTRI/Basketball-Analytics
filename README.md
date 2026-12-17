# Basketball AI review pipeline

Reusable, auditable video analysis for Michael's scouting workflow. Current version is a development baseline requiring human review. The earlier Serbia–Slovenia sample is preserved in its original folder.

**Local web application:** double-click `Start Film Room.cmd`, or run `python tools/serve_workspace.py --open-browser`, then open **http://127.0.0.1:8780/** in Chrome. The app has a film library, real video uploads/background inference, annotated playback, player tables, event comparisons, scouting drafts and downloads. See [workspace setup, tested behavior and upload limitations](docs/film-workspace.md). The accepted France–Canada video is unchanged; complete automatic statistics and 90% accuracy remain unfinished.

The current five-minute checkpoint is documented in [`docs/clip-resume-2026-12-17.md`](docs/clip-resume-2026-12-17.md): 14 of 16 reviewed attempts match by time, eight matched shooters are correct, and five events have the correct player, result and shot value together. Four proposals have no reference match. Complete automatic player statistics are **not yet reliable**. Automatic predictions, reviewed clip totals and official full-game references remain separate. The earlier six-minute baseline is retained in [`docs/automatic-pipeline.md`](docs/automatic-pipeline.md) as experiment history.

## Layout

- `src/basketball_ai/`: reusable inference and evidence/statistics logic.
- `config/`: per-game configuration; local machine paths stay untracked.
- `tools/`: media preparation and review/export utilities.
- `tests/`: evidence, counting and comparison-scope tests.
- `models/manifest.json`: required model identity and acquisition/handoff notes.
- `docs/requirements.md`: feature-by-feature feasibility and the 10-hour round ceiling.
- `data/<game>/`: local source media/reference; never committed.
- `outputs/<game>/<run>/`: cached model predictions, audit evidence, comparison and deliverables; never committed.

## Environment

Use Python 3.12. The tested local CUDA environment is currently the sibling `serbia-slovenia-demo/.venv` and GTX 1650 (4 GB). PyTorch CUDA installation is separate from this package. FFmpeg must be on PATH. Pin the actual tested package versions in `environment-lock.txt` before handing off an environment.

For a fresh environment, install a compatible PyTorch build from its official index, then `python -m pip install -e .[download]`. Model checkpoints must be supplied separately and match the model manifest. No paid cloud service or automatic model training is required for the initial evaluation.

```powershell
$env:PYTHONPATH = "$PWD/src"
& '../serbia-slovenia-demo/.venv/Scripts/python.exe' -m basketball_ai.cli doctor --weights 'models/checkpoint_best_ema.pth'
& '../serbia-slovenia-demo/.venv/Scripts/python.exe' -m unittest discover -s tests -v
```

Example inference (use a decoded local video and valid interval):

```powershell
python -m basketball_ai.cli detect --video data/france-canada/q1_opening.mp4 --duration 120 --fps 6 --weights models/checkpoint_best_ema.pth --output outputs/france-canada/baseline
```

Inference has no box-score input. Metadata records source/checkpoint hashes, interval, cadence and threshold. A run refuses to resume against changed settings. Pending values remain null rather than pretending to be measured zeroes. See the requirements document before interpreting metrics.

## Sharing

Only this curated repository is intended for code review. Do not share the surrounding personal workspace or older scratch repository wholesale. Exclude source video, private correspondence, financial details, credentials, caches, environments and model weights from Git. Model/data redistribution rights need to be confirmed before distributing those files. No repository has been published or access granted.

## Current France–Canada results

The [resumed checkpoint](docs/clip-resume-2026-12-17.md) improves timing matches from 13 to 14 of 16, correct matched shooters from five to eight, and jointly correct events from three to five. Player-attributed dribbles increase from eight to ten of thirteen detected cycles. The packet now also includes all sixteen reviewed shooting events and a portable, source-labelled box-score comparison page. These reviewed values remain separate from automatic predictions; full-game and clip scopes remain separate. The accepted movie is unchanged. Complete automatic stats and 90% accuracy remain unfinished.

The [previous five-minute refinement](docs/clip-refinement-2026-12-17.md) increased player-attributed dribbles from two to eight and jointly correct shooting events from two to three of sixteen. Its results are retained for comparison. The current checkpoint has 102 passing software tests. `../Friday Meeting - France Canada/meeting.html` contains the unchanged accepted video, current CSVs, comparison and scouting-evidence drafts. The packet uses the same local review server with `--demo '../Friday Meeting - France Canada'`.

**Active scope (17 December): five-minute demonstration.** Full-recording jobs were cancelled at the user's request. The [detailed clip architecture and roadmap](docs/clip-demo-architecture.md) maps every requested metric to its inputs, calculation and remaining detection gaps. `../Five Minute Demo - France Canada/` preserves the original five-minute checkpoint. Start the current packet from this repository with `python tools/serve_clip_demo.py --demo '../Friday Meeting - France Canada' --port 8776`, then open `http://127.0.0.1:8776/meeting.html` in Chrome. Calculation support is not complete automatic detection or a 90% accuracy claim.

**Client presentation restored:** the preferred client demo is the unchanged earlier reviewed presentation, copied to `../france_canada_client_demo.mp4`. It preserves reviewed player names, approximate reviewed shot zones and the original statistics cards. The video-only possession/dribble render below was rejected as a client presentation because automatic identities and shot locations degraded the display. Keep it as a separate experimental diagnostic, not the replacement client demo. Restoring the presentation does not establish autonomous statistical accuracy.

Jersey-only improvements preserve the accepted base rather than rebuilding the court or shooting layers. See [presentation preservation and label-only OCR](docs/presentation-preservation.md). Additional names are display hypotheses marked `?`; they do not change statistical attribution. The local filtered label master is under `outputs/france-canada/jersey_display_v4/`.

The combined client overlay adds possession/dribble cards only in unused header space on that frozen jersey-improved video. It keeps the reviewed court/shot display and bottom statistics cards. See [client control overlay and reproduction](docs/client-control-overlay.md); `outputs/france-canada/client_control_v1/` retains the combined master, subtitles and provenance. Possession/dribble counters remain partial video estimates, separate from the reviewed shooting presentation.

The subsequent [control refinement](docs/control-refinement.md) retains that display and updates only the header metrics: 13 detected cycles, 31 possible bounces and 27.1% visible-control coverage. These remain incomplete estimates; all 13 detected player identities are unresolved. Additional floor-level neural crops and strict same-controller temporal evidence supply the change. Official/manual counts are not prediction inputs. Run and comparison artifacts are under `outputs/france-canada/control_v2/`.

The latest [meeting readiness checkpoint](docs/meeting-readiness.md) adds unique torso relinking of raw OCR. Two detected dribbles now have provisional player attribution; control coverage remains 27.1%. A fresh shooting evaluation has one jointly correct event out of 18, so 90% readiness is not established. `../Michael Meeting - France Canada/index.html` collects the video, AI/reference CSVs, report drafts and comparison/readiness sheets. It covers the six-minute excerpt, not three complete games. The visual layout and existing labels/maps remain frozen outside the header.

The subsequent [Friday progress checkpoint](docs/friday-progress.md) connects dense ball observations to shot inference and adds a causal release gate. Timing precision improves to 71.4% with 15/18 reference attempts matched; jointly correct events improve to 2/18. Missing-stat review rules now propose rebounds, assists, turnovers, steals and blocks without silently crediting totals. The packet is refreshed with progress and review-queue CSVs. The accepted video is unchanged because its displayed control values are unchanged. Seventy software tests pass; complete player stats, full-game processing and 90% validation remain unfinished.

[Full-game development](docs/full-game-development.md) adds a sourced all-stat ledger with lineup/substitution arithmetic, bounded full-recording acquisition/inference, 96 unreviewed annotation seeds and a guarded RF-DETR training entry point. Seventy-eight tests pass. This is calculation/training infrastructure; complete event detection and model training are not claimed. Live full-recording state is `outputs/france-canada/full_game_job_v1/job_status.json`.

The latest video-only possession/dribble sample is `outputs/france-canada/control_v1/presentation/France Canada - Possession and Dribbles.mp4`. It retains the film-room UI and adds current control, observed control time, 11 detected dribble cycles and 32 possible bounces. Control coverage is only 21.9% of eligible live view; full possession percentages are suppressed. All detected dribble player identities remain unresolved. These are partial estimates, not complete player totals. See [possession/dribble logic, limitations and reproduction](docs/possession-dribbles.md). Thirty tests cover the combined pipeline; they do not establish event accuracy.

The earlier reference-assisted client video is `outputs/france-canada/presentation_v3/France Canada - Michael Sample.mp4`: the accepted Serbia–Slovenia film-room design, 1920×1080 at 25 FPS, 362 seconds of film and a ten-second reviewed-statistics slate. The adjacent player shooting CSV and reviewed-versus-official CSV distinguish reviewed results from autonomous model predictions. The original low-frame-rate diagnostic videos remain available as development baselines.

`outputs/france-canada/France Canada - Review Summary.html` records the earlier initial audit, raw comparison status and Word draft. See `docs/round-findings.md` for the current feasibility assessment. This is still an excerpt evaluation, not a completed full-game automatic statistical service.

The local model binaries are now centralized under `models/`: the RF-DETR checkpoint and `easyocr/` detector/recognizer. They match the SHA-256 values in the manifest and remain excluded from Git. The working Python environment remains the sibling `.venv`; do not copy that environment into a source checkout.

## Reproduce review and evaluation

The following commands assume this repository is the working directory and the package is installed in the selected Python environment. Prefer `python -m basketball_ai.cli` on Windows; endpoint application control may block newly generated console-script EXE wrappers.

```powershell
python -m basketball_ai.cli doctor --weights models/checkpoint_best_ema.pth
python -m basketball_ai.cli detect --video data/france-canada/q1_opening.mp4 --duration 362 --fps 6 --weights models/checkpoint_best_ema.pth --output outputs/france-canada/baseline
python tools/build_review.py --video data/france-canada/q1_opening.mp4 --run outputs/france-canada/baseline --output outputs/france-canada/review_v2
python tools/scoreboard_ocr.py --video data/france-canada/q1_opening.mp4 --models models/easyocr --output outputs/france-canada/scoreboard_v2
python tools/jersey_ocr.py --video data/france-canada/q1_opening.mp4 --detections outputs/france-canada/baseline/detections.jsonl --tracks outputs/france-canada/review_v2/tracks.jsonl --roster data/france-canada/roster.json --models models/easyocr --output outputs/france-canada/jersey
python tools/evaluate_excerpt.py --data data/france-canada --run outputs/france-canada/review_v2 --scoreboard outputs/france-canada/scoreboard_v2/scoreboard_observations.json --output outputs/france-canada/evaluation
python tools/build_summary.py --data data/france-canada --output outputs/france-canada
python -m unittest discover -s tests -v
```

The review/evaluation tools depend on separately captured, local reference files. Capture and validate those through `export_reference.py`; never send them into raw detector inference. The roster contains names/numbers only. The latest presentation adds bounded reviewed identities, reviewed shooting events and game-specific calibration, as described below. Automatic attribution and held-out validation remain pending. A movie with smooth boxes is not evidence of correct statistical attribution.

For Word export, install `.[reports]` or use the bundled document Python environment containing `lxml`. Supply the retained client template explicitly with `tools/export_word.py --template ... --content ... --output ...`; private templates are not in Git. Export checks sentence counts and preserves all package parts except the document body and source-link relationships. Final pagination was rendered with installed Microsoft Word and checked page by page.

## Validation and development

Nine unit tests cover evidence counting, duplicate rejection, unknown values, comparison scopes, replay/score reversals and game-clock normalization. The GPU detector and full local review pipeline were also run on the game excerpt. These checks establish software behavior; they do not establish basketball event accuracy. No model training or held-out model-accuracy claim has been performed.

The copied detector checkpoint also passed a separate one-frame CUDA inference smoke check with a new empty Hugging Face cache and both Hugging Face/Transformers offline modes enabled. The existing trained checkpoint did not need an additional model download for that check.

`environment-lock.txt` records the tested ML environment. Install the specified CUDA PyTorch wheels from the official PyTorch index before using the lock file on another machine. Document-export packages belong to the optional reports environment. Source formatting uses Black 25.1.0; development tool binaries are untracked.

## Client presentation pipeline

The client presentation uses the same design and visual components as the accepted Serbia–Slovenia presentation, while reading this game's data. It runs with the Windows Segoe UI fonts. Raw predictions are retained separately; original demos and client documents are not modified.

1. `refine_sample.py`: class-agnostic NMS, camera-motion compensation, colour-gated association and short, labelled gap estimates. Jersey evidence is linked only through unique box overlap.
2. `refine_rim_ball.py`: a separate CUDA inference pass on basket crops, preserving checkpoint/source hashes and all raw observations.
3. `merge_ball_path.py`: brown-ball appearance gates, forward/backward optical-flow checks, face rejection and bounded same-camera interpolation. Observed/flow-supported and estimated states remain distinct.
4. `calibrate_sample.py` then `stabilize_sample_court.py`: four game-specific reviewed lane anchors, SIFT/RANSAC registration, physical-bounds rejection and bounded smoothing. Uncalibrated views pause the map; no older game's homography is reused.
5. `propose_sample_shots.py`: poses plus ball/rim cues and scoreboard observations, with duplicate grouping and single-frame rejection. No official scoring or reviewed event file is read.
6. `verified/identity_intervals.json` and `verified/reviewed_shots.json`: assistant visual review of jersey crops/film, with official event-reference assistance. Mixed trajectories are trimmed. These decisions are not represented as autonomous predictions or client approval.
7. `compare_reviewed_sample.py`: accepted shooting-event aggregation, same-interval reference checks and separate full-game context. Rebounds, assists and other unreviewed categories stay pending.
8. `render_client_sample.py`: normal-speed 25 FPS source film, interpolated local boxes only within the same scene, reviewed identities, court panels, cumulative shooting cards and the final comparison slate.

The new reviewed sample contains 18 attempts (16 FG and two FT), nine scoring/attempting players and 19 points in total. Its reviewed shooting fields match the same-interval official reference. That agreement uses reference assistance and is not an independent model-accuracy result. An internal development diagnostic improves one-to-one temporal candidate coverage from 10/18 to 15/18 while reducing proposals from 38 to 27; shooter identity and outcome are not validated by temporal proximity alone.

The saved app now includes [24 Michael-format Word scouting drafts and individual/ZIP downloads](docs/player-word-reports.md). All final pages were rendered and reviewed; six sections contain 4–5 sentences each. Supported film observations and labelled official full-game context are included; unsupported judgments remain pending. The accepted video is unchanged. The current full software suite passes 116 tests.
