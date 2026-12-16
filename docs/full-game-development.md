# Full-game statistics and training: implementation versus evidence

**Superseded scope, 17 December 2026:** the user requested a four–five-minute demonstration instead. Full-recording jobs were cancelled. Use [the five-minute architecture](clip-demo-architecture.md) for the active plan; the acquisition notes below describe the earlier approach.

The requested final deliverable is not yet complete. The current accepted presentation remains unchanged. This phase adds the full-stat ledger engine, real acquisition/inference jobs, and a supervised-training workflow; it does not convert reference totals or unknown observations into AI detections.

## Full-stat ledger

`game_ledger.aggregate_game` supports points, field goals, two/three-point shots, free throws, all four shooting percentages, offensive/defensive/total rebounds, assists, turnovers, steals, blocks, personal fouls and dribbles. `LINEUP` and `SUB` events validate five distinct same-team players and legal entering/exiting identities. Accepted scoring events update on-court plus/minus only when complete lineup evidence is explicitly provided. Unresolved scoring or missing lineups cannot silently produce certified plus/minus. Efficiency requires all its component metrics to be declared complete; missing inputs remain unavailable.

This engine calculates the supplied accepted ledger, not unseen game events. Source is required on each event; automatic, human-reviewed and official-reference events cannot be mixed in one ledger. The existing shot/dribble predictions and defensive review candidates remain separate. Detection, scoring judgment and completeness validation are still needed before publishing complete player totals. No new full-game counts have been claimed from this arithmetic implementation.

Example CLI: `python tools/aggregate_game_ledger.py --roster <identity-only-roster.json> --ledger <sourced-event-ledger.json> --output <fresh-output-directory>`.

## Full recording

The recording metadata indicates 7,005 seconds including intro and breaks. The earlier local clip covers only the opening 362 analyzed seconds. A direct download was blocked by network permissions; the authorized retry is downloading the full public recording without cookies. `full_game_job_v1/job_status.json` is the live processing state. Once the download completes and the source manifest/decoded duration pass validation, the queued job runs the existing local detector at six FPS over the recording. That stage produces **raw object detections**, not a finished full-game box score. Quarter/clock alignment, identity continuity, calibration and event validation follow. If acquisition fails or times out, the job reports that instead of processing a partial file as a complete game.

Commands are `fetch_video.py --url ... --start 0 --duration 7005 --height 1080 ...` and `run_full_game_job.py --video ... --source-manifest ... --fetch-pid <download-worker-pid> --weights ... --output <fresh-job-directory>`. The job has a bounded two-hour acquisition wait. No human billable hours are automatically added for waiting or GPU inference.

## Training data and runner

`export_training_review.py` exported 96 source frames with raw model-proposed COCO boxes and an annotation task manifest under `data/france-canada/training_review_v1/`. All tasks are unreviewed and unassigned to splits. They are annotation seeds, not ground truth, and the development excerpt cannot be described as an untouched benchmark.

Correct the box classes/coordinates and identity labels, then construct `train/`, `valid/` and `test/` folders with `_annotations.coco.json`. A `reviewed_manifest.json` must include each image's split, file name, reviewer, reviewed status, group ID and SHA-256, plus `annotation_sha256` for each split. The validator checks the exact checkpoint class mapping, actual image dimensions, label/image hashes, box bounds, minimum split sizes, training class coverage, and rejects the same image or possession/game group appearing in different splits. Minimum sizes are a preflight sanity check, not enough to establish statistical accuracy.

`training_runner.py` uses the locally installed RF-DETR training API. It defaults to preflight and requires `--train` to invoke fitting. The starting configuration is batch size one with gradient accumulation eight, local checkpoint weights, and external experiment logging disabled. Training VRAM and accuracy have not been benchmarked. **No new model training has been performed**, because reviewed labels/splits are not present. Running on unreviewed model predictions would not establish the requested accuracy.

Example preflight: `python tools/training_runner.py --dataset <reviewed-coco-dataset> --weights models/checkpoint_best_ema.pth --output <fresh-training-run>`. After approval, add `--train --epochs 20`; do not use the evaluation set for training or checkpoint selection.

Seventy-eight software tests cover ledger arithmetic, substitutions/plus-minus, unresolved/mixed-source exclusions, reviewed-data gates, image integrity and split leakage, alongside prior pipeline tests. These tests do not establish basketball accuracy. Complete official fouls, omitted substitutions, player scouting judgments and missing broadcast actions can require additional reviewed or official evidence. That evidence retains its provenance.
