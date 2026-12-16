# December 18 meeting: current evidence and unfinished scope

Michael's requested outcome is three annotated games, per-player AI box scores and scouting reports, with timestamped events, official comparisons and a defined 90%+ validation target. This outcome is not complete. The current processed scope is only France–Canada video seconds [0,362). France–USA and France–Lithuania have not been processed.

## Current iteration

`relink_automatic_jerseys.py` reuses raw neural number-crop readings, ignores their old display track IDs, and uniquely associates the crop centre with an automatic track's torso. Current torso-image team colour must agree or be unresolved. Strict multi-frame consensus, partial-digit rejection and local time bounds apply. The identity-only roster supplies spelling, not statistical labels. No reviewed identity intervals or official counts enter inference. This relink accepted 1,027 readings across 139 consensus intervals.

On `control_v3/run_02`, two of 13 detected dribble events now have provisional automatic player attribution (Canada #1 at 52.33333s and #12 at 76.13333s), versus none in the previous control run. Eleven detected player identities remain unresolved. Supported controller samples with identities rose from 114 to 182. This is attribution coverage, not validated identity accuracy.

An additional missing-ball neural handler pass made 70 crop inferences, produced 27 raw ball proposals and recovered three more neural ball observations (2,197 to 2,200). It did not raise the 27.1% visible-control coverage or change the 13 detected/31 possible cycle counts. Preserve that negative result rather than claiming a tracking breakthrough.

The relinked tracks were also used for a fresh, frozen shooting run, `automatic_v2/run_01`. Compared with the earlier run, correct shooter identity among the 15 temporal matches rose from two to three, with one wrong and 11 unknown. Jointly correct player/value/outcome shot events rose from 0/18 to 1/18. Timing-only precision remains 62.5% and recall 83.3%, using a three-second tolerance. These are development comparisons, not held-out accuracy or 90% readiness.

Both prediction pipelines reproduced byte-identically in an isolated stage with non-staged project JSON/JSONL/CSV access blocked. Official and reviewed data are used only by the subsequent evaluator/report exports. No manual count correction is hidden inside the predictions. The accepted visual player labels, reviewed shot zones and bottom statistics remain the frozen source display; only the two header cards are updated, now with controller names when automatic evidence supports them.

## Meeting folder

`../Michael Meeting - France Canada/` contains an offline HTML dashboard, annotated video, 24-player detected box-score CSV, separate official full-game and same-excerpt shooting CSVs, a reviewed shooting ledger export, AI-versus-official comparison, timestamped AI events, video scoreboard observations, per-player dribble counts, 24 report drafts in CSV, the existing three-player Word/PDF draft, and accuracy/three-game readiness sheets. A ZIP bundles the CSVs and reports without the large movie.

Unsupported metrics are blank/pending, including unvalidated rebounds, assists, turnovers, steals, blocks, fouls, substitutions, plus/minus and EFF. The existing reports preserve their review/reference provenance. Unsupported scouting claims cannot be filled from a box score. Full-game official values are context only and must not be compared as if the excerpt were a complete game.

`Player box score - our detections.csv` provides plain column names for each player's points, baskets made (FGM), shooting, dribbles, rebounds, assists, turnovers, steals, blocks and deflections, with supporting event IDs. It contains only the pipeline's partial detections; unsupported counts stay blank. For convenient review, the existing technical AI box-score CSV also appends `reference_excerpt_*` and `reference_full_game_*` columns. These never overwrite AI values and cannot be treated as one shared game scope. Basketball defensive events stay separate rather than inventing a combined "tackles" count.

## Validation gate before expanding

Agree accuracy definitions and scope with Michael, including unknown/missed events and identity coverage. Label held-out possessions independently: ball/controller, each bounce, shooter, outcome and identity. Measure per-event precision/recall, joint attribution, count errors and coverage; do not average a majority of zero-stat cells into an impressive accuracy percentage. Keep a test set out of training/review. Establish reliable France–Canada performance and then use the other two matches as separate generalization tests. Do not promise all full-game deliverables or 90%+ accuracy by Friday based on this excerpt.

The same ten-hour round cap remains. Processing runtime and newly generated artifacts do not fabricate human timesheet entries. The CSV bundle excludes private correspondence, finances, credentials, models and original client templates.
