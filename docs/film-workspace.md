# Local basketball film workspace

Start **`Start Film Room.cmd`** from the repository folder. It starts the local application at **http://127.0.0.1:8780/** and opens Chrome. Keep its terminal open while using the application. If the app is already running, open that address instead of starting another copy. No hosting service, account, cloud upload or API key is required.

Alternatively, from this repository with the tested Python environment active:

```powershell
python tools/serve_workspace.py --port 8780 --open-browser
```

## What is working

- A persistent film library with the saved five-minute Franceâ€“Canada project.
- Video uploads, configurable start/length (up to 300 seconds), local model processing, progress/logs and cancellation. Jobs queue one at a time to share the GPU.
- Annotated video playback with byte-range seeking, downloadable MP4s and clickable shot timestamps.
- All requested box-score columns, searchable player tables, six-section scouting evidence drafts and CSV/ZIP downloads.
- Separate AI, reviewed-clip and official full-game views for the saved project. Its player table defaults to the [combined box score](combined-boxscore.md): official full-game standard stats and separately labelled partial clip dribbles in one table/CSV. Clip-only and single-source views remain available; new uploads without references default to AI. The CSV button downloads the selected view. The exact existing video, names, court positions and shooting display are preserved.
- A frozen event-by-event comparison: 18 AI proposals, 14/16 timing matches, 8 correct matched shooters, 5/16 jointly correct events, four unmatched proposals. These accuracy figures have not improved merely because they are shown in a new interface.
- All 16 retained reviewed shooting events are available, with actual roster names and timestamps. They are explicitly reviewed/reference-assisted, not silently relabelled as AI predictions.
- **Additional stats** gives a direct view of full-game official rebounds, assists, turnovers, steals, blocks and fouls for all 24 players, with team/bench rows kept separate. CSVs and scouting reference context are described in [the additional-statistics guide](additional-reference-stats.md). Automatic clip counts for these categories remain unvalidated.

## New uploads versus the saved demonstration

New footage runs real inference. It never receives the saved game's statistics or court positions. The existing RF-DETR object/action model, YOLO pose weights and EasyOCR run locally. The worker normalizes a bounded clip, tracks players across same-scene frames, resets at cuts, reads owned jersey-number crops, selects neural ball observations and permits at most 0.25 seconds of forward/backward-checked optical flow. Existing causal-release and rim/scoreboard gates generate shot proposals. Control/dribble logic uses measured wrist/handler contacts and down-floor-up ball motion.

The upload path is a new, less-refined general baseline; it does **not** reproduce all the specialized dense-ball/jersey/court refinements in the saved Franceâ€“Canada checkpoint. Do not replace the accepted demonstration with a new upload render on the assumption they have equal accuracy.

The Franceâ€“Canada profile reuses **only identity metadata** (team, jersey, name) and the tested FIBA **Q1** scoreboard crop layout. Use gameplay footage from the matching broadcast layout. Other games should use the generic profile and a roster with the configured light/dark team codes. The initial team classifier supports light versus dark uniforms; arbitrary similar-colour uniforms are not validated. A roster lookup supplies a name only after repeated visible jersey evidence; it does not supply scoring totals.

**Automatic per-clip court calibration is not implemented in this upload path.** It deliberately displays no invented 2D player or shot positions. Without calibration or a sufficiently supported video-scoreboard change, shot value/outcome remains unresolved. The generic profile has no validated clock/score crop configuration, so live-control coverage and certified dribble counts can remain unavailable even when ball motion is observed. Rebounds, assists, turnovers, steals, blocks, personal fouls, complete substitutions, plus/minus/EFF and full scouting evaluations are not complete automatic detectors. Showing all columns does not establish detection of every category.

Analysis time depends on clip length, model startup and GPU load. A five-minute upload is a background analysis, not an instant result. Select the start of gameplay when uploading a longer recording.

## Validation and protection

A real six-second source was uploaded through HTTP and processed into 72 model observations and a 144-frame annotated MP4, CSVs and a valid ZIP. The first verification attempt exposed a court-JSON shape mismatch; the worker was fixed and the repeat passed. That short run returned no accepted shot predictions and is a pipeline integration check, **not** evidence of good shot recall. The failed attempt is retained as an archived internal verification record.

Browser checks cover the dashboard, 24 reviewed player rows, all 16 comparison rows, six scouting sections, downloads and upload form. Byte-range media requests return HTTP 206. All **116 software tests pass**. Software tests exercise CSRF/local-host checks, private-file/path guards, interval limits, duplicate roster handling, interrupted-job recovery, configured team codes and empty-roster/uncalibrated inference. Source and model hashes accompany new results. No model training or external AI API use is claimed.

The server binds only to loopback. Mutating requests require its per-session token, allowed Host and same-origin checks. Uploaded names are not used as filesystem paths. Only a fixed set of assets and project-file types is served. Uploaded videos, generated jobs, models, logs and review data remain outside Git. This is a local development application, not a hardened public multi-user service.

## Code and storage

- `src/basketball_ai/workspace.py`: job state, validation, APIs and media delivery.
- `tools/analyze_upload.py`: actual upload inference and artifact creation.
- `assets/workspace/`: independent web UI; the accepted video renderer/assets are preserved.
- `outputs/workspace/`: local uploads and persistent job directories.
- `tools/serve_workspace.py`: startup entry point.
- `tools/export_player_reports.py`: template-preserving Word report export; see [player Word reports](player-word-reports.md).

The review API can calculate separately sourced human-review ledgers using the existing game-stat aggregator. It never edits frozen model predictions. A complete on-screen review editor, arbitrary broadcast calibration, three-game validation and 90% automatic accuracy remain future work.
