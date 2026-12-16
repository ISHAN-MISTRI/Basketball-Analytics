# Michael's requirements and current limits

This round has a 10-hour ceiling for work, not a promise of a complete automatic product. Initial evaluation is France–Canada, FIBA U17 2026, video LW87yF2KZ-U. Inference outputs must be saved before comparison/review. Imported box-score values must never be presented as AI predictions.

| Requirement | What is feasible | Current position / dependency |
|---|---|---|
| PTS, FGM/FGA, 2PM/2PA, 3PM/3PA, FTM/FTA | Deterministic totals from a complete, attributed shot ledger | Autonomous shooter, attempt and outcome recognition is unvalidated. Misses, tip-ins, free throws and replay duplicates are difficult. Human review is currently required. |
| FG%, 2P%, 3P%, FT% | Straightforward arithmetic | Depends on accurate made/attempt counts. Zero attempts yields no percentage, not a made-up 0% accuracy. |
| OREB, DREB, REB | Event recognition plus possession/team attribution | Need missed-shot outcome, rebound possession and correct identity. Team/dead-ball rebounds must stay separate. |
| AST, TO, STL, BLK | Can generate review candidates and compile accepted labels | Definitions require context and official scoring judgment. Ball loss is not always a turnover; a deflection is not always a steal/block. |
| PF | Can read a visible official signal or associate official events | Not reliably inferable from visual contact alone. Off-ball and administrative fouls can be absent from broadcast. |
| Substitutions and +/- | Computable from complete lineup intervals and scoring | Broadcast may omit substitutions. Do not derive a person's lineup from a local track ID; exact +/- remains pending. |
| EFF | Arithmetic over the agreed complete box-score fields | Formula documented in stats.py. Not evidence that its underlying counts are correct. |
| Clock, quarter, score, video timestamp | Video time is exact within decoded media; scoreboard OCR is feasible | OCR needs temporal validation and must distinguish shot clock from game clock, replays and graphic changes. |
| Team/player tracking and names | Detection, local tracks, jersey OCR proposals and roster matching | Occlusions, tiny jerseys and cuts still require review. Identity coverage is not accuracy. |
| Dribbles and possession | Feasible on clear, reviewed possessions | Complete dribble counting is not validated; ball occlusion and low sampling cadence lose bounces. Possession changes need actual control rather than nearest-player distance. |
| Court map / shot locations | Camera-specific calibration and approximate player floor support points | Previous game's homographies must not be reused. Reviewed calibration remains an honest fallback. |
| Body/athleticism | Qualitative observations from clear, repeated film examples | Exact height, weight, wingspan, speed or jump height cannot be inferred reliably from uncalibrated broadcast. |
| Shooting / position offense / defense/rebounding | Evidence-linked drafts in Michael's format | Use actual reviewed possessions; keep unsupported claims pending. Four–six sentences per section normally; seven–eight only exceptionally, never above eight. |
| Miscellaneous / overall rating | Verified context and scout-reviewed synthesis | Background and professional ceiling are not tracking outputs. Predictions of pro success cannot be treated as measured facts. |

## Evaluation rules

### Current client-demo boundary

The accepted UI and player labels are a review-assisted display, with approximate reviewed shot zones. Possession/dribble cards read a separate frozen video-inference ledger. Improving these cards must not modify shooting attribution, names, court calibration or report facts. Keep `automatic`, reviewed and official values separate even when manually corrected events are used for a demonstration. A smaller unknown count is an improvement only when supported by evidence; it is not an accuracy score.

The immediate dependency order for Michael's full list is: (1) evaluate ball/control/jersey identity on labelled held-out possessions; (2) complete an attributed shot ledger, including free throws, to derive PTS, makes/attempts and all shooting percentages; (3) validate miss-to-rebound and pass-to-score sequences for OREB/DREB/REB and assists; (4) evaluate turnover/steal/block candidates with scorer review; (5) reconcile complete lineup/substitution intervals and the scoring timeline before computing plus/minus; (6) derive EFF only when all required inputs are present. Fouls and substitutions omitted by the broadcast can require an official feed or explicit review. Clock/period/score OCR and video/game-clock event timestamps must remain independently validated throughout. No pending category should be populated merely to make the demo appear complete.

- Full-game official totals are compared only with a full-game prediction ledger. Excerpts use independently annotated events for the exact same half-open interval.
- Freeze raw model proposals before loading official scoring references into the evaluation/review stage.
- Keep raw AI, human-reviewed events and official reference in different files with provenance.
- Report false positives, missed events, unresolved shooter/outcome and coverage. A reviewed output is not automatic-model accuracy.
- All players can have a report template, but players without sufficient reviewed film keep the relevant sections pending.
- Training is not the first step. Collect representative failures and held-out labels before fine-tuning. The local 4 GB GPU is tested for inference; training is not yet benchmarked.

## This round's staged allocation (ceiling, not logged hours)

1. Input validation and reference capture: up to 1 hour.
2. Clean reusable runner and independent baseline: up to 2 hours.
3. Same-interval event audit and targeted fixes: up to 3 hours.
4. Evidence-linked 4–6-sentence report drafts: up to 2 hours.
5. Validation, comparison summary and handoff: up to 2 hours.

Stop at the cap and show completed evidence and remaining gaps. Do not automatically bill all ten hours or fabricate work intervals.
