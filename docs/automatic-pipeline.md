# France–Canada: video-only automatic shooting evaluation

## Result and limits

The current run is `outputs/france-canada/automatic_v1/run_04/`. Its 382-second client video retains the accepted Serbia–Slovenia layout, with 362 seconds of film and two ten-second comparison slates. The rendered film is 1920×1080 at 25 FPS. RF-DETR detections and wide-view neural pose estimates are sampled at 6 FPS; smooth boxes between them are interpolation, not extra measurements. Additional jersey OCR reads approximately two frames per second around video-generated candidate windows.

The output is now automatic, but complete player statistics are not reliable. The frozen run predicts 24 attempts. A one-to-one three-second timing comparison matches 15 of the 18 reference events, leaving nine unmatched predictions and three missed reference attempts. Timing association alone does not certify a real shot. Among the 15 matches, shooter identity is correct twice, wrong once and unresolved 12 times. Outcome is correct seven times, wrong twice and unresolved six times. Shot value is correct 11 times, wrong once and unresolved three times. **No event has all three fields correct together.** Do not present temporal recall as player-statistics accuracy.

Three reference attempts lack a temporal match: the France dunk around clip 62.8s, France three-point shot around 125.1s, and Canada make around 247.4s. The error CSV also preserves every wrong attribution, unresolved field and unmatched prediction, including replay/duplicate-like activity. None is silently deleted after comparison.

The prediction summary reports five attributed events, ten resolved outcomes and two events with every field populated. Populated does not mean correct: both fully populated decisions fail the joint reference check. Player CSV counts describe detected and attributed events only. Unknown outcomes and shot types are explicit, and unmeasured non-shooting categories stay pending. A zero predicted count does not establish a verified zero for the player.

## What reads what

| Stage | Inputs | Output |
|---|---|---|
| Raw RF-DETR | Source video, checkpoint | Player, ball, rim and action detections |
| Refined association | Raw detections, video-derived scene geometry, raw jersey OCR | Local tracks; no reviewed identity decisions |
| Additional jersey OCR | Video torso crops, roster names/numbers | Fallible number hypotheses |
| Neural pose | Source video, official pretrained YOLO11n-pose checkpoint | Wrists/arms matched geometrically to local tracks |
| Pose-based torso OCR | Shoulders/hips crop the jersey more tightly | Further raw OCR readings |
| Shot decisions | Video detections, motion, wrists, OCR, video scoreboard and court geometry | Frozen predictions with unresolved fields |
| Comparison | Frozen predictions, official same-interval event labels, reviewed reference timestamps | Misses, unmatched predictions and attribute errors |
| Rendering | Frozen predictions for film counters; comparison only for end slates | Client film-room video |

The roster contains identity metadata only: player ID, team, number and name. The predictor rejects scoring/reference file paths and roster scoring fields. It does not read the earlier reviewed shot or identity lists. Video scoreboard OCR is video evidence, not imported official scoring data; score deltas do not supply player names. A nearest preceding team attempt can receive a tentative make/value from the on-screen score, which can be wrong when attempts overlap or replay delays occur.

The court still uses four manually selected floor anchors, followed by automatic registration, physical checks and bounded smoothing. Shot zones come from the automatically selected player's foot projection and are approximate; calibration is not an automatic court-keypoint model. The ball fusion cache reads geometry only. Independently regenerating raw-OCR tracks produced byte-identical frame geometry to the earlier run; reviewed identity labels never influence that ball path.

`source_isolation_check.json` records a stronger separation check: all seven prediction input files were copied into an isolated staging directory. A Python file-access guard blocked project JSON/JSONL/CSV reads outside that directory, making official and reviewed files unavailable. Re-running prediction produced the **same byte-for-byte prediction file**, SHA-256 `d0369d125733f09e35253838b1ca065817c7b8f33b9c78a1e79c398c64207a42`. Evaluation also asserts that this hash is unchanged afterward.

## Reproduction

Activate the tested Python environment and run from this repository. Initial detection, scene tracking, raw jersey OCR, ball fusion, scoreboard OCR and court calibration commands are described in the README. The following commands use those retained local caches; private video and reference files are not committed.

```powershell
$game = 'outputs/france-canada'
$auto = "$game/automatic_v1"
$video = 'data/france-canada/q1_opening.mp4'
$roster = "$auto/roster_identity_only.json"
python tools/refine_sample.py --data $game --output "$auto/tracking" --identity-evidence raw-ocr
python tools/propose_sample_shots.py --detections "$game/baseline/detections.jsonl" --tracks "$auto/tracking/refined_tracks.json" --scoreboard "$game/scoreboard_v2/scoreboard_observations.json" --extra-ball "$game/presentation_v3/ball/rim_ball_detections.jsonl" --output "$auto/shot_proposals.json"
python tools/enrich_automatic_jerseys.py --video $video --tracks "$auto/tracking/refined_tracks.json" --proposals "$auto/shot_proposals.json" --roster $roster --models models/easyocr --output "$auto/tracking/enriched_tracks.json"
python tools/enrich_automatic_poses.py --video $video --tracks "$auto/tracking/enriched_tracks.json" --ball "$game/presentation_v3/ball/ball_path.json" --proposals "$auto/shot_proposals.json" --weights models/yolo11n-pose.pt --output "$auto/tracking/pose_enriched_tracks.json" --output-proposals "$auto/shot_proposals_pose.json"
python tools/enrich_automatic_jerseys.py --video $video --tracks "$auto/tracking/pose_enriched_tracks.json" --proposals "$auto/shot_proposals_pose.json" --roster $roster --models models/easyocr --pose-torso --output "$auto/tracking/pose_ocr_tracks.json"
python tools/predict_video_shooting.py --detections "$game/baseline/detections.jsonl" --tracks "$auto/tracking/pose_ocr_tracks.json" --ball "$game/presentation_v3/ball/ball_path.json" --scoreboard "$game/scoreboard_v2/scoreboard_observations.json" --court "$game/presentation_v3/court_stable/court_map.json" --proposals "$auto/shot_proposals_pose.json" --roster $roster --output "$auto/new_run"
python tools/evaluate_automatic_shooting.py --predictions "$auto/new_run/predictions.json" --reference "$game/verified/reviewed_shots.json" --official-excerpt "$game/evaluation/official_excerpt_shot_ledger.json" --output "$auto/new_run/comparison"
python tools/render_automatic_sample.py --video $video --tracks "$auto/tracking/pose_ocr_tracks.json" --predictions "$auto/new_run/predictions.json" --ball "$game/presentation_v3/ball/ball_path.json" --court "$game/presentation_v3/court_stable/court_map.json" --roster $roster --comparison "$auto/new_run/comparison/evaluation.json" --output "$auto/new_run/France Canada - Video Only AI.mp4"
```

Prediction refuses to overwrite an existing frozen file; choose a new run directory. The evaluation timing annotations describe the same official events and are checked against the official excerpt ledger before comparison. Full-game totals are not treated as excerpt ground truth.

## Models and next development step

The original RF-DETR and EasyOCR files remain pinned in `models/manifest.json`. This round adds an official pretrained YOLO11n-pose checkpoint, tested on the GTX 1650, for wrist association. It was downloaded from the official Ultralytics assets release; no basketball fine-tuning was performed. Its package reports AGPL-3.0, so commercial deployment/handoff licensing must be resolved before distribution. Model binaries remain local and ignored by Git. Optional pose dependencies are in `.[pose]`, and the actual tested environment is locked separately. See [the model documentation](https://docs.ultralytics.com/models/yolo11/) for the supported pose task.

The next useful work is a video-labelled set covering releases, missed shots, putbacks, free throws, passes, blocks, replays and jersey changes. Correct ball-to-shooter ownership and identity continuity before extending to a full game. Keep a separate game segment for held-out validation. This excerpt has already been used for development and is not a blind benchmark. Full-game assists, fouls, substitutions and plus/minus have not been implemented or validated in this round.
