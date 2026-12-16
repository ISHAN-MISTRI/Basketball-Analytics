# Evidence-based control refinement

The `control_v2/run_01` prediction run uses additional floor-level neural observations and bounded temporal control inference. It does not read reviewed identities, manually supplied counts or official statistics. The accepted client movie is frozen: only the two existing header cards are updated. All names, film, court maps, shot markers and original statistics remain on the source video.

## Measured changes on the same [0,362) excerpt

| Measure | Previous run | New run |
|---|---:|---:|
| Neural ball observations at 15 FPS | 2,174 | 2,197 |
| Resolved visible-control time | 40.133 s | 49.800 s |
| Eligible live wide-view control coverage | 21.9% | 27.1% |
| Unresolved eligible time | 143.533 s | 133.867 s |
| Detected dribble cycles | 11 | 13 |
| Possible bounces, separate | 32 | 31 |
| Detected cycles with unknown team | 2 | 1 |
| Detected cycles with unknown player | 11 | 13 |

Canada has 27.933 seconds of observed control, France 21.867. Their internal shares of resolved time are not whole-game possession shares and remain off the UI. Four stopped-clock bounces remain excluded. All 11 earlier detected cycles have a new detection within 0.2 seconds. The two additions at 71.13333 and 71.46667 seconds show two distinct bounces in source-frame grids. This is a selected development check, not a held-out accuracy or full-recall measurement. More detections and fewer unknown seconds alone do not establish reliability. Complete player attribution is still unresolved.

## Changes and limits

`refine_bounce_roi.py` selects lower-body/floor crops around frozen automatic bounce proposals, never official or reviewed events. The existing RF-DETR checkpoint performed 693 additional crop inferences and produced 418 raw ball proposals. The standard image/size/face/continuity filters accept observations before counting. No new training or fabricated ball coordinates are used.

`predict_ball_control.py --temporal-control` enables two optional rules. First, unclear torso colour may be resolved by at least five same-scene, same-track colour observations within 0.4 seconds, with at least 90% agreement. Second, a gap up to 0.8 seconds between supported contacts from the same controller/team can be resolved only when every intervening ball sample is observed or bounded image-tracked, at least 70% (and at least three) are neural detections, normalized ball geometry is plausible, and no opposing/ambiguous controller, stopped/unknown clock, cut or close-up intervenes. This is offline temporal inference using both endpoints, not a real-time latency claim. Missing-ball gaps remain unknown.

The original dribble evidence thresholds remain: neural floor observation, observed down/floor/up motion, hand/handler contact before and after, sufficient neural samples, running clock and duplicate rejection. Possible events are not silently promoted by lowering those thresholds. No named-player credit is imported from the review-assisted visual layer.

Forty-eight software tests pass, including missing-ball, competing-player, stopped-clock and camera-cut exclusions. A guarded isolated reproduction, with non-staged project JSON/JSONL/CSV access blocked, produced byte-identical predictions. Comparison and provenance are retained under `control_v2/run_01/`. The previous frozen predictions remain unchanged.

## Reproduce

Use the working ML environment from the repository and fresh output directories:

```powershell
python tools/refine_bounce_roi.py --video data/france-canada/q1_opening.mp4 --detections outputs/france-canada/control_v1/dense_detector/detections.jsonl --tracks outputs/france-canada/automatic_v1/tracking/pose_ocr_tracks.json --control outputs/france-canada/control_v1/run_02/possession_dribbles.json --previous-roi outputs/france-canada/control_v1/handler_roi.jsonl --weights models/checkpoint_best_ema.pth --output outputs/france-canada/control_v2/floor_roi.jsonl
python tools/track_control_ball.py --video data/france-canada/q1_opening.mp4 --detections outputs/france-canada/control_v1/dense_detector/detections.jsonl --tracks outputs/france-canada/automatic_v1/tracking/pose_ocr_tracks.json --extra outputs/france-canada/control_v2/floor_roi.jsonl --output outputs/france-canada/control_v2/ball_refined.json
python tools/predict_ball_control.py --tracks outputs/france-canada/automatic_v1/tracking/pose_ocr_tracks.json --ball outputs/france-canada/control_v2/ball_refined.json --scoreboard outputs/france-canada/scoreboard_v2/scoreboard_observations.json --roster outputs/france-canada/automatic_v1/roster_identity_only.json --temporal-control --output outputs/france-canada/control_v2/run_01
python tools/add_control_header.py --video ../france_canada_client_possession_dribbles.mp4 --control outputs/france-canada/control_v2/run_01/possession_dribbles.json --output outputs/france-canada/control_v2/presentation/France-Canada-Control-Improved.mp4
python -m unittest discover -s tests -v
```

Michael's full statistical scope and staged dependencies remain in [requirements.md](requirements.md). Reviewed corrections must retain their provenance and must not be represented as autonomous model accuracy. The same ten-hour round cap applies; inference runtime is not automatically added to a human timesheet.
