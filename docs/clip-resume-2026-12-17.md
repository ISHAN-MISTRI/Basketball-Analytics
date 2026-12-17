# Resumed checkpoint: identities, separate attempts and complete reviewed shooting

The five-minute France–Canada packet now includes **all sixteen retained reviewed shooting events**, a complete reviewed shooting box score, frozen automatic detections, an event-by-event comparison and a source-labelled player-stat viewer. The accepted movie, names, ball display and court geometry remain byte-identical. New analysis appears in the data files and review pages; it does not silently replace the movie's reviewed presentation.

## Measured change since the saved checkpoint

Both columns cover video **[0,300)** seconds and use the same retained reference-assisted shooting ledger. This is development evaluation, not held-out performance.

| Measure | Saved checkpoint | New selected run |
|---|---:|---:|
| Automatic shot proposals | 17 | 18 |
| Timing-matched reference attempts | 13 / 16 | 14 / 16 |
| Missed reference attempts | 3 | 2 |
| Proposals with no reference match | 4 | 4 |
| Timing precision / recall | 76.5% / 81.3% | 77.8% / 87.5% |
| Correct / wrong / unknown matched shooter | 5 / 0 / 8 | 8 / 0 / 6 |
| Correct / wrong / unknown matched outcome | 8 / 0 / 5 | 8 / 0 / 6 |
| Correct player, value and outcome together | 3 / 16 | 5 / 16 |
| Player-attributed detected dribbles | 8 / 13 | 10 / 13 |
| Eligible live-control observation coverage | 32.1% | 32.1% |

The extra timing match remains unresolved in some attributes, so the unknown-outcome count increases. Zero wrong names among matched attempts is not zero error across the output: four unmatched proposals and six unresolved matched shooters remain. Full event correctness is 5/16, not 87.5%; the latter is timing recall only. **90% automatic statistical accuracy has not been achieved.** Dribble identity/count accuracy still needs independent cycle labels.

## What changed

**Jersey localization.** `refine_target_jerseys.py` examines torso crops around automatically unresolved shot actors. A direct cropped RF-DETR-number experiment produced no usable readings and was retained as an unsuccessful experiment. Text localization plus the local OCR recognizer then produced thirteen roster readings in each of two passes. Repeated images are deduplicated before voting; those raw read counts are not independent player counts. An additional broad-context action experiment was retained but not selected for prediction inputs.

**Ownership and continuity.** `jersey_ownership.py` uses visible shoulder/hip polygons to distinguish overlapping loose player boxes. Distinct measured torsos can remain separate when legs or coarse boxes overlap; genuinely overlapping torsos still cause abstention. A number cannot transfer between teams merely because it is a substring of another number. Consensus can follow a directly measured pose across a missed object box, but cannot cross a scene cut or an absent unsupported person. The continuity check no longer demands an extra frame after the event/number anchor. A one-frame view-mode classification glitch no longer overrides continuously observed identity in the same scene.

**Free throws.** At a stopped clock with an isolated, calibrated free-throw-line actor and measured ball contact, two independent full-number readings may support identity through the same visible track. The usual four-reading rule remains the default. Crops and confidence thresholds remain in the evidence record; identities are hypotheses until evaluated, not copied from the reference score sheet.

**Separate shot attempts.** `shot_episodes.py` separates distinct neural release groups only when rim observations intervene. It preserves the first attempt's original context, excludes the preceding miss from a continuation's release search and does not split rapid dead-ball gestures when the video clock is stopped or stopping. This recovers a second shot that the old grouping merged. Merely creating more candidates did not qualify an experiment for selection; the comparison records false proposals and unresolved fields as well.

**Outcomes.** A conservative post-rim recovery/unchanged-score rule is implemented in `shot_outcomes.py`. It requires multiple observed controller samples, unchanged video-scoreboard evidence and no intervening attempt. It did not add outcome credits in this selected sample. No outcome or shooter was filled from official totals.

## Deliverables and their scopes

Open `Friday Meeting - France Canada/meeting.html`, then the **player box-score viewer** (`boxscores.html`). It has four views:

1. Automatic detections from the five-minute clip, including partial dribble estimates.
2. Reviewed shooting totals from all sixteen retained reference-assisted events.
3. Same-clip AI/reviewed shooting comparison, with percentage differences shown as percentage points.
4. Official full-game box scores, clearly separated from the clip.

The player table includes every requested box-score column. A dash is unavailable/undefined data, not a measured zero. The full-game reference cannot validate five-minute totals. Body/athleticism and other scouting judgments are not obtainable from a numerical box score alone.

Key portable files:

- `Complete reviewed shot events.csv`: sixteen rows with names, jerseys, periods, video/game-clock times, makes/misses, values and per-event shooting contributions.
- `Complete reviewed shooting box score.csv`: all 24 players, complete shooting aggregation over those events; unreviewed non-shooting fields remain blank.
- `Every reviewed shot vs AI.csv`: every reference attempt paired with its automatic prediction or marked missed.
- `Unmatched AI shot proposals.csv`: all four unmatched proposals, not hidden from the comparison.
- `AI detected player box score.csv`: partial automatic counts and coverage limitations.
- `Official full-game box score - reference.csv`: the separate full-game reference transcription.
- `Player scouting evidence - drafts.csv`: evidence drafts, not complete player evaluations.

`Data and reports.zip` contains the data and review pages; share `demo_share.mp4` separately. The server URL `http://127.0.0.1:8776/` only works on this computer. The pages and CSVs can also be opened locally; accepting/editing events requires the local review server.

## Reproduction and validation

New experiments are under `outputs/france-canada/friday_clip_v3/`. The selected shooting run is `shooting_15/`; control is `control_01/`. Automatic input files contain no official statistics or reviewed event labels. The identity roster contains names/numbers/team only. Input hashes are saved with each run. The sixteen-event export reads the reference **after** automatic predictions have been frozen and never writes prediction files.

The selected shooting hash is `0441cdc81c09e95204deef22b93530df4a6080b9d0adff7889b3ecd746daee7e`; control is `cc703c8438c6a98dd42f37d7945e87797ec97120394dee24bff891386b363d8f`. Both reproduce byte-for-byte under `isolation/` with unstaged project data blocked. A deliberate reference-file read is rejected during that check. All 102 software tests pass, including an end-to-end source-separation, clip-boundary and portable-archive check. Software checks cover ownership ambiguity, same-team/cross-team digit conflicts, target-frame boundaries, camera cuts, putbacks, dead-ball grouping and recovery evidence.

The final shooting invocation uses the earlier detector/ball/court/clock caches, `tracks_targeted_03.json`, the new `control_01/possession_dribbles.json`, and `--causal-release --temporal-evidence --track-consensus --event-ownership --split-releases`. Use a fresh output directory. `export_reviewed_clip.py` and `build_boxscore_view.py` generate the reviewed CSVs and the portable viewer. Their `--help` and stored manifests identify required inputs. No new model training or model-weight changes are claimed.

From the repository root, with the tested Python environment active, the cached evidence can be reproduced without rerunning GPU detection. These commands refuse to overwrite frozen predictions:

```powershell
$clipBefore = 'outputs/france-canada/friday_clip_v2'
$clipCurrent = 'outputs/france-canada/friday_clip_v3'
$clipControlArgs = @(
  '--tracks', "$clipCurrent/tracks_targeted_03.json",
  '--ball', "$clipBefore/fused_04/ball_dense.json",
  '--scoreboard', "$clipBefore/inputs/scoreboard.json",
  '--roster', "$clipBefore/inputs/roster.json",
  '--output', "$clipCurrent/reproduce_control",
  '--temporal-control', '--track-consensus'
)
python tools/predict_ball_control.py @clipControlArgs
$clipShootingArgs = @(
  '--detections', "$clipBefore/fused_04/detections.jsonl",
  '--tracks', "$clipCurrent/tracks_targeted_03.json",
  '--ball', "$clipBefore/fused_04/ball.json",
  '--scoreboard', "$clipBefore/inputs/scoreboard.json",
  '--court', "$clipBefore/inputs/court.json",
  '--proposals', "$clipBefore/proposals_wrist_03.json",
  '--roster', "$clipBefore/inputs/roster.json",
  '--control', "$clipCurrent/reproduce_control/possession_dribbles.json",
  '--output', "$clipCurrent/reproduce_shots",
  '--causal-release', '--temporal-evidence', '--track-consensus',
  '--event-ownership', '--split-releases'
)
python tools/predict_video_shooting.py @clipShootingArgs
```

The portable viewer was checked in Chrome: AI/reviewed/full-game selection, same-clip comparison, percentage-point differences and visible source/scope labels. All linked local packet files and the ZIP integrity check pass. The server was restarted with the refreshed packet, so its cached event-review state matches the new files.

The movie hash remains `0bf57e95da592bc48c339fb4fee0c73d288dc43c58bcd16e5d8752f53a8953b8`. Earlier raw runs, rejected experiments and the saved checkpoint remain available. Rebounds, assists, turnovers, steals and blocks still have candidate/review workflows; personal fouls, complete substitutions, clip plus/minus/EFF and complete scouting evaluations remain unvalidated. The official full-game CSV is supplied as context, not substituted into those automatic clip fields.
