# Friday preparation: connected shot observations and missing-stat candidates

This iteration preserves the accepted movie exactly. The new possession/dribble header text matches the accepted control run at every sampled time, so the existing video remains correct for those displayed values. Player labels, the two court panels, reviewed shot markers and original statistics cards are not rebuilt. The improvements below appear in the refreshed prediction CSVs, comparison audit and review queue.

## Shot detection change

The older shot pipeline still read the legacy six-FPS ball path. `prepare_shot_observations.py` now aligns the denser neural observations to each shot-analysis frame within 0.04 seconds and the same camera scene. It supplements unknown observations and uses higher-confidence agreeing neural observations; conflicting observed paths are not blindly replaced. No new ball coordinates are interpolated. Existing basket-crop neural detections and near-frame global detections supply additional rim evidence. Current torso-image colours inform analysis-only team association. None of these changes modify display geometry or reviewed labels.

The aligned shot inputs contain 1,003 neural ball observations, compared with 718 previously, plus 114 image-supported observations. Short-gap estimates remain separately labelled and do not supply shot-count evidence. The optional strong-neural appearance fallback recovers two dense observations when colour is ambiguous but neural confidence and hand/continuity evidence are strong; it does not increase the measured 27.1% control coverage.

`predict_video_shooting.py --causal-release` rejects wrist-only raised-arm episodes without adequate rim/action evidence. When temporal rim evidence exists, shooter/release candidates after the first rim arrival are excluded. This reduces rebound/pass poses being mistaken for the preceding shot. Defaults retain the earlier behavior for reproducibility.

| Same-excerpt development metric | Previous checkpoint | New checkpoint |
|---|---:|---:|
| Shot predictions | 24 | 21 |
| Timing-matched reference attempts | 15/18 | 15/18 |
| Unmatched predictions | 9 | 6 |
| Missed reference attempts | 3 | 3 |
| Timing precision | 62.5% | 71.4% |
| Timing recall | 83.3% | 83.3% |
| Correct matched shooter | 3 | 4 |
| Wrong matched shooter | 1 | 1 |
| Unknown matched shooter | 11 | 10 |
| Jointly correct player/result/value | 1/18 | 2/18 |

There is a tradeoff in outcomes: wrong outcomes fell from two to one, but unresolved outcomes rose from six to seven; correctly resolved outcomes remain seven. These are development results, not held-out accuracy or a 90% claim. `friday_v1/shooting_02` and `friday_v1/control_01` reproduce byte-identically with non-staged project data access blocked. Official/reference inputs are read by the separate evaluator, not prediction.

## Missing-stat implementation

`event_candidates.py` implements review-proposal rules for offensive/defensive rebounds, assists, turnovers and steals. Rebounds need a model miss and stable post-rim control; assist candidates need teammate control before a model-made field goal; turnover/steal candidates need a same-scene opposing control transition with continuous observed ball evidence and no nearby shot. Block candidates combine the existing neural block-action class, opponent-shot timing and wrist-ball proximity. All output events have `review_required` and `counted_in_box_score=false`.

The excerpt produced three candidates: an OREB at 93.33333s, an AST at 96.33333s, and a DREB at 230.4s (provisionally Canada #11). Their definitions and identities still require review. Upstream shot/team/control errors can invalidate a candidate. No turnover, steal or block candidate passed the present rules. Absence of a candidate is not a verified zero. Fouls, substitutions and complete lineups still need dedicated evidence; plus/minus and complete EFF remain unavailable. These features are not described as complete automatic stat detectors.

The updated meeting folder includes `Detection progress - before and after.csv`, `Missing stats - review candidates.csv`, `Missing stats - readiness.csv`, refreshed 24-player AI/reference CSVs and a 70-row timestamped AI ledger. Scouting drafts keep unsupported sections pending. The video is the same accepted presentation; its reviewed shooting display is distinct from the new automatic shooting CSV.

## Reproduction inputs

Use a fresh output folder with the tested environment. The retained run is `outputs/france-canada/friday_v1/`:

1. `track_control_ball.py --neural-appearance-fallback`, using the existing dense detector, `control_v3/automatic_tracks.json` and `control_v3/gap_roi.jsonl`, produces `ball_dense.json`.
2. `prepare_shot_observations.py` takes the raw tracks, legacy ball path, dense ball/detections, baseline detections and basket ROI cache; it writes the aligned `shot_inputs/`.
3. `predict_video_shooting.py --causal-release` takes aligned tracks/ball/detections, the existing automatic pose proposals, video scoreboard OCR, calibrated court cache and identity-only roster; it writes `shooting_02/`.
4. The independent `evaluate_automatic_shooting.py` compares that frozen prediction with the retained same-excerpt reference. No evaluated values are copied back into predictions.
5. `predict_ball_control.py --temporal-control` produces `control_01/`; `propose_missing_stats.py` takes that control cache, automatic shots, dense ball and optional aligned block-action evidence to write `stat_candidates_02/`.
6. `compare_detection_progress.py` compares evaluation summaries. `build_meeting_packet.py --candidate-dir ... --progress-csv ...` refreshes the portable dashboard, CSVs and ZIP.

Seventy software tests pass, including wrong-scene/time alignment, conflicting ball observations, wrist-only false attempts, missing-ball transitions, stopped clocks and block candidate constraints. These tests establish software behavior, not basketball accuracy. The full three-game / 90% requirement remains unfinished. The same ten-hour round cap applies; no human billable hours are inferred from tool runtime.
