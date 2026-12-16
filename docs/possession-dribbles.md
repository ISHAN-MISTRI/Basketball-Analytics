# Video-only possession and dribble sample

This is an experimental visible-ball analysis of France–Canada clip seconds [0,362), not a complete game-statistics service. The accepted 1920×1080 film-room UI is retained. Court projection still uses manually anchored calibration followed by automatic image registration; court anchors do not enter possession/dribble counting.

## Frozen result

`outputs/france-canada/control_v1/run_02/possession_dribbles.json` contains 11 detected dribble cycles, 32 possible bounces and four stopped-clock bounces excluded from the live count. These are separate categories, not 43 confirmed dribbles. Canada has three detected cycles, France six, and two have unresolved teams. All 11 detected cycles have unresolved player identity. Player totals stay null when attribution is unavailable; zero must not imply a measured absence.

The video clock and wide-view filter identify 183.667 seconds of eligible live view. The algorithm resolves control for 40.133 seconds: Canada 21.733, France 18.400. The remaining 143.533 seconds are unresolved. Coverage is 21.9%, so the UI suppresses possession percentages and displays observed seconds and coverage. The internal 54.2%/45.8% values describe only resolved control and must never be presented as overall possession shares.

## Evidence and decisions

The existing RF-DETR checkpoint runs at 15 FPS over 5,430 source frames. A second pass performs 3,529 automatically selected handler crops, yielding 2,154 additional raw ball proposals. Ball colour/size gates and face rejection filter proposals. Checked forward/backward optical flow may bridge at most 0.20 seconds after a neural anchor. The final cache has 2,174 neural observations, 260 image-tracked observations and 2,996 unknown samples. No coordinate interpolation or blind prediction supplies ball-counting evidence.

Existing 6 FPS player/pose geometry is interpolated only within a camera scene. A candidate controller needs ball-to-wrist proximity (at most 0.22 body heights) or a learned ballhandler box overlapping the tracked person. Close competing scores remain unknown. Acquisition requires three supported samples; short retained ownership gaps are estimates and do not add timed control. Cuts and close-ups reset ownership. Jersey names require raw OCR consensus; a roster supplies names/numbers only. Teams are inferred from image colour inside neural shoulder/hip torso regions, with a narrow torso fallback. White CAN/navy FRA is this game's explicit uniform mapping, not a learned universal team classifier.

A dribble requires a visible down–floor–up trajectory, normalized floor height 0.80–1.15 of the player's box, amplitudes at least 0.16 body heights on each side, and the same controller's hand support before and after. A detected cycle needs at least three neural ball observations, a neural floor observation, no observation gap over 0.101 seconds, unambiguous control, valid geometry and a running video clock. A 0.27-second refractory interval prevents duplicate cycles. A fully observed cycle may support control between its hand contacts, but cannot invent missing ball coordinates or identities.

Missing hand returns, larger observation gaps, flow-only floor observations and uncertain clock evidence produce possible events. Stopped-clock bounces are excluded. Only running-clock wide views contribute control time. The scoreboard is OCR from the video, not an official event feed. Passes, occlusion, weak pose, clock OCR errors, deflections and replay views remain failure modes. This measures visible controller time, not official team-possession duration through every pass or shot.

## Independence and validation

The counting tool reads automatic tracks, the neural/image-supported ball cache, video scoreboard OCR, and an identity-only roster. It has no official statistics, reviewed shooting events, reviewed identities or court-map input. Inputs and checkpoints retain SHA-256 provenance. Official data appear only on the separate shooting comparison slates. The shooting prediction run remains unchanged: zero of 18 reference attempts had jointly correct automatic timing, identity, value and outcome. Adding dribble detection does not establish reliable player shooting totals.

Thirty unit tests cover the combined pipeline, including bounce cycles, camera motion, missing evidence, cuts, clock exclusion, competing controllers, passes, unknown totals and torso colour. Source-frame grids for all 11 selected detected candidates were visually checked during development and show bounce motion. This selected check is not independent held-out accuracy or an exhaustive count of missed bounces. No new model training was performed. Further improvement needs labelled ball/contact trajectories and held-out event/identity evaluation before promising complete stats.

## Reproduction

Run from the repository using the tested Python environment. Existing automatic player/pose/OCR and scoreboard caches are prerequisites; see `docs/automatic-pipeline.md` and their retained input manifests. Use a fresh output directory rather than overwriting frozen predictions.

```powershell
$c = 'outputs/france-canada/control_v1'
$t = 'outputs/france-canada/automatic_v1/tracking/pose_ocr_tracks.json'
$s = 'outputs/france-canada/scoreboard_v2/scoreboard_observations.json'
$r = 'outputs/france-canada/automatic_v1/roster_identity_only.json'
$v = 'data/france-canada/q1_opening.mp4'
python -m basketball_ai.cli detect --video $v --duration 362 --fps 15 --threshold 0.3 --weights models/checkpoint_best_ema.pth --output "$c/dense_detector"
python tools/track_control_ball.py --video $v --detections "$c/dense_detector/detections.jsonl" --tracks $t --output "$c/ball_dense.json"
python tools/predict_ball_control.py --tracks $t --ball "$c/ball_dense.json" --scoreboard $s --roster $r --output "$c/run_01"
python tools/refine_control_ball_roi.py --video $v --detections "$c/dense_detector/detections.jsonl" --tracks $t --ball "$c/ball_dense.json" --control "$c/run_01/possession_dribbles.json" --weights models/checkpoint_best_ema.pth --output "$c/handler_roi.jsonl"
python tools/track_control_ball.py --video $v --detections "$c/dense_detector/detections.jsonl" --tracks $t --extra "$c/handler_roi.jsonl" --output "$c/ball_refined.json"
python tools/predict_ball_control.py --tracks $t --ball "$c/ball_refined.json" --scoreboard $s --roster $r --output "$c/run_02"
python tools/render_automatic_sample.py --video $v --tracks $t --predictions outputs/france-canada/automatic_v1/run_04/predictions.json --ball "$c/ball_refined.json" --court outputs/france-canada/presentation_v3/court_stable/court_map.json --roster $r --comparison outputs/france-canada/automatic_v1/run_04/comparison/evaluation.json --control "$c/run_02/possession_dribbles.json" --output "$c/presentation/France Canada - Possession and Dribbles.mp4"
python -m unittest discover -s tests -v
```

The presentation has 362 seconds of film and three ten-second audit slates, 9,800 frames at 25 FPS, no audio. CSV exports separate detected, possible and excluded events and preserve timestamp/uncertainty reasons. Predictions are frozen before evidence review and rendering.
