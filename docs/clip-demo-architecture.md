# France–Canada: five-minute demonstration architecture

Prepared 17 December 2026. Scope: decoded film interval **[0,300) seconds**, not a complete game. This replaces the full-recording plan; those jobs have been cancelled. The accepted annotated presentation remains the visual baseline.

The achievable deliverable is a five-minute film-room demonstration, a per-player CSV, timestamped event ledger, six-section scouting notes and an error comparison for that same interval. Every requested statistical category has a calculation/review path. **Automatic detection of every category and 90% accuracy are not achieved.** A realistic meeting should distinguish those two facts.

The [17 December refinement checkpoint](clip-refinement-2026-12-17.md) records the subsequent improvements and the latest Friday packet. The figures below retain the baseline for comparison.

### Baseline checkpoint for this exact clip

| Measure | Result |
|---|---:|
| Frozen AI shot proposals | 17 |
| Reference-assisted reviewed attempts | 16 |
| One-to-one timing matches within three seconds | 13 |
| Timing precision / recall | 76.5% / 81.3% |
| Correct shooter, outcome and value together | 2 of 16 reference attempts |
| Detected dribble cycles / automatically named cycles | 10 / 2 |
| Non-shooting review candidates | 3 |

The sharing video is 300 seconds, 1920×1080 at 25 FPS. All 7,500 decoded master frames match the accepted source prefix. Software validation passes 82 tests; HTTP export checks verify all 24 roster rows, required stat columns, retained notes and rejection of incomplete/invalid input. Software checks do not measure sports accuracy. A fresh browser visual check has not been performed.

## 1. Preserve what already works

The accepted master already contains the preferred player names, jersey overlays, ball display, calibrated court map, basket locations and statistics layout. Do not rerun its renderer merely to add a new statistical rule. Decode its first 7,500 frames and encode a lossless five-minute master; create a separate browser-friendly sharing copy. Compare the decoded master against the accepted source frame by frame. Lossy sharing compression is expected to change pixels slightly.

Keep improvements behind a separate analysis branch and local review page until they pass regression checks. Record source-video, model, configuration and prediction hashes. Never overwrite raw detections, reference labels, older demos or an accepted event list. The visible names and shot-map locations include prior review and calibration; they are not evidence of independent automatic identity or shot-location accuracy.

## 2. Components and data flow

```mermaid
flowchart TD
    A[Local five-minute film] --> B[Scene and replay boundaries]
    B --> C[Player, ball, rim and pose observations]
    C --> D[Track identity and confidence]
    D --> E[Control, bounce, pass and shot state machines]
    E --> F[Frozen automatic event proposals]
    F --> G[Independent event evaluation]
    H[Same-interval reference labels] --> G
    F --> I[Video review and corrections]
    I --> J[Separate reviewed event ledger]
    J --> K[Stats arithmetic, lineups and scouting evidence]
    K --> L[Player CSV, ledger JSON and scouting CSV]
    K -. template export integration .-> M[Michael-style Word report]
    N[Accepted presentation master] --> O[Unchanged five-minute video]
```

The detector and raw event generator do not receive official statistics. A roster lookup may supply names and jersey numbers; it supplies no performance totals. Comparison reads frozen predictions afterward. Human confirmations produce a separate ledger rather than silently rewriting AI predictions.

### Perception: retain the local stack first

Use the existing RF-DETR checkpoint for players, ball and rim; the current player tracker, EasyOCR and optional local pose model remain available. First improve where inference looks and how evidence is combined. Large replacement models are not the first dependency on a GTX 1650 with 4 GB VRAM.

**Ball:** combine full-frame proposals with high-resolution player-hand, floor and rim crops. Keep raw neural observations distinct from optical-flow-supported estimates. Reject implausible speed/size changes, faces and static court markings. Fuse only within one camera scene; use short motion predictions to bridge visibility gaps, not to count an unseen bounce. Clear trajectory history on a cut or replay. Measure ball recall separately during dribbles, airborne shots and occlusion.

**Player identity:** select sharp, sufficiently large front/back torso crops across each track; run OCR on several independent frames; combine confidence-weighted votes with team and roster constraints. Resolve a number only when repeated evidence agrees. Do not force an ambiguous digit into the closest roster number. Gate identity propagation at track crossings and scene cuts. Retain alternatives and evidence crops for review. These analysis changes must not overwrite accepted display identities until validated.

**Clock and score:** OCR scoreboard regions independently of player tracking. Use repeated readings, period boundaries and plausible transitions to suppress noise. The clock can stop; do not map game clock from wall time with one linear offset. Retain observed anchors and return unknown across an unobserved interruption. The existing film overlay stays untouched while this timeline is validated.

## 3. Event logic

Maintain explicit states: live/dead ball, team control, player control, pass in flight, shot in flight, loose ball and unknown. A ball near a player is only one feature. Combine wrist/torso distance, relative motion, repeated observations and competing candidates. Use hysteresis so one noisy frame cannot transfer possession. Never infer a steal merely because control becomes unknown.

A dribble proposal needs a controlled down–floor–up trajectory associated with the same player, with minimum time/separation between cycles. Count a supported cycle once. Distinguish a possible bounce from a detected bounce; an occluded floor contact remains uncertain. Team control and individual ball control are different concepts: a pass does not necessarily end team possession. Report observation coverage alongside any possession duration.

For shooting, find release before rim approach, associate the shooter with pre-release control, group repeat proposals, and reject replay duplicates. Classify make/miss using ball/rim trajectory and independent scoreboard change as a consistency check. Determine 2/3 points from the releasing player's feet in a reliable court calibration, with an uncertainty band around the line. Free throws require dead-ball setup and the correct attempt sequence. A ball near the rim is not enough to certify a shot or scorer.

Reference decisions should follow the [FIBA statistics manual](https://assets.fiba.basketball/image/upload/documents-corporate-fiba-statisticians-manual-2024-v2.pdf): rebound credit needs an eligible miss and recovery; assist credit involves scoring judgment; steals require defensive causation; blocks require an eligible shot intervention; personal fouls follow official decisions. These distinctions are why proximity rules alone cannot establish complete player statistics.

## 4. Every client requirement mapped to implementation

“Calculation ready” below means the event-ledger arithmetic works. It does not certify automatic detection or completeness.

| Requirement | Inputs and engineering checks | Current five-minute status |
|---|---|---|
| PTS, FGM, FGA | Unique shot ID, player, outcome and value; count accepted attempts only | Automatic proposals exist; reviewed calculation ready |
| 2PM, 2PA, 3PM, 3PA | Shot value with calibrated release position or reviewed film evidence | Calculation ready; automated value can be unresolved |
| FTM, FTA | Individual one-point attempts; reject replay duplicates | Calculation ready; automatic attempt classification incomplete |
| FG%, 2P%, 3P%, FT% | 100 × made / attempts for each class; no denominator means unavailable | Calculation ready |
| OREB, DREB, REB | Eligible missed shot, recovery controller/team and live-ball context; REB = OREB + DREB | Rebound candidates exist; review needed |
| AST | Trace pass/control before scoring; examine whether the action merits credit | Candidate rule exists; contextual review needed |
| TO | Verify team-control loss and responsible player; separate dead-ball and offensive-foul outcomes | Candidate rules exist; broadcast gaps unresolved |
| STL | Link a defensive action to a matching opponent turnover, not merely a track switch | Candidate rules exist; contact attribution unvalidated |
| BLK | Link defensive contact to a shot and resulting trajectory; exclude ambiguous legal/official decisions | Candidate rules exist; visual/official review needed |
| PF | Clock-aligned referee/official call plus player identity | Review entry/calculation ready; no validated automatic foul detector |
| +/- | Seed both five-player lineups, apply every substitution in order, then score changes while on court | Calculation ready; starting lineups and substitutions need verification |
| EFF | PTS + REB + AST + STL + BLK − (FGA−FGM) − (FTA−FTM) − TO | Calculation ready; withheld until all components are declared reviewed |
| Substitutions | Verified entering/exiting IDs, team and timestamp; enforce five distinct teammates | Review entry and validation ready; automatic substitution detector unfinished |
| Game clock and period | Scoreboard OCR anchors, stop/start state and quarter validation | Existing OCR observations; event editor can retain verified values |
| Running score | Independent scoreboard observations cross-checked against accepted scoring events | Existing scoreboard pipeline; complete synchronized event timeline needs review |
| Video timestamp | Decoded frame time; half-open clip boundaries avoid double counting | Available on proposals and reviewed events |
| Official clock timestamp | Attach verified scoreboard/official event anchor; retain alignment quality | Supported event field; alignment gaps remain |
| Possession and dribbles | Control state machine, observed bounce cycles and explicit visibility coverage | Existing partial automatic estimates; no complete player totals certified |
| Six scouting sections | Player-specific evidence IDs and clip limits; normally 4–6 sentences each | Notes entry and all-player scouting CSV ready; new review-to-Word integration remains |

Every exported player row has the roster name, team and jersey. A person not observed in this clip does not receive invented basketball evaluations. A fully reviewed category with no event may be zero. An unreviewed category remains unavailable. A zero shooting denominator has no percentage. If an event type never occurs in five minutes, show that the system supports it through labelled software fixtures; do not present the fixture as an event from this game.

Scouting should describe observable actions under Body/athleticism, Shooting, Position offense, Defense/rebounding, Miscellaneous and Overall rating. Use the existing Michael-template exporter after converting reviewed evidence and notes to its content schema. Do not extrapolate a full-game rating from two possessions. The current review page exports notes as CSV and JSON; it does not yet automatically produce new Word reports.

## 5. Working review and export workflow

From the workspace root:

```powershell
& './serbia-slovenia-demo/.venv/Scripts/python.exe' basketball-ai/tools/serve_clip_demo.py --demo 'Five Minute Demo - France Canada' --port 8776
```

Open `http://127.0.0.1:8776` in Chrome. The local page displays the accepted five-minute film. Loading a proposal seeks its time without accepting it. Confirm the player, shot result/value where relevant, clock and evidence ID. Add missing events, starting lineups and substitutions explicitly. Save the selected player's six scouting notes. Export produces a new reviewed box-score CSV, scouting CSV and JSON ledger under `exports/`, without changing frozen AI files.

Only check completeness after reviewing the entire clip for every category, including dead balls. Only check lineup completeness after verifying both initial lineups and every change. The server validates roster membership, duplicate IDs, event bounds, shot outcome/value, legal substitutions and provenance. Exported JSON preserves the reviewer and notes. CSV files contain all 24 roster rows, with unavailable values kept distinct from reviewed zeroes. The server binds to this computer only; a localhost URL is not a client sharing link. Share the exported files and video instead.

## 6. Comparison and acceptance

Compare **[0,300)** predictions only with **[0,300)** reference events. The FIBA final box score is full-game context and cannot validate five-minute totals by itself. Use time-aligned play-by-play and film review for the comparison labels. The existing reference-assisted ledger is useful for development, not an untouched independent benchmark.

Report shot timing precision and recall, shooter accuracy, outcome accuracy, shot-value accuracy and jointly correct events. For possession/dribbles, manually label control intervals and individual cycles on a separate segment; score time-weighted control agreement and player-attributed event precision/recall. Also report unresolved coverage. For identities, examine track switches and per-player attribution, not just attractive overlays. Include every false detection, miss and unresolved event in the comparison CSV.

A proposed production gate is at least 90% precision and recall **and** 90% correctly attributed complete events on an independently labelled, untouched sample, with useful coverage. Michael should agree the exact metric and tolerance first. Many empty box-score cells must not inflate an accuracy percentage. Five minutes is a demonstration, not sufficient evidence across all rare event classes, cameras or games.

## 7. Prioritized roadmap within the existing round

| Step | Deliverable and exit condition | Dependency / effort guidance |
|---|---|---|
| A — scope and protection | Five-minute video, immutable inputs, pixel regression, cancelled full-game jobs | Implemented in this pass |
| B — establish clip truth | Review all 300 seconds, initial lineups, scoring and non-scoring actions; retain evidence | Human review required; roughly 2–4 active hours depending on visibility |
| C — complete reviewed packet | Export every supported metric, timestamped events and six-section notes; check identities and totals | Working review/export path; roughly 1–2 active hours after B |
| D — report and meeting checks | Integrate notes with Word template, compare same-scope files, inspect report/video and prepare error examples | Roughly 0.5–1 active hour after B/C; extend only within remaining authorized budget |
| E — automation experiments | Improve ball crops/identity voting, then validate one event category at a time | Separate from reviewed accuracy; no guaranteed deadline or 90% promise |
| F — other two matches | Reuse accepted renderer and pipeline; recalibrate each camera/game and validate separately | Start after this clip passes agreed acceptance and budget is confirmed |

These are planning estimates, not timesheet entries. The France–Canada cap stays ten hours; previous user-confirmed work remains separately recorded. Waiting, downloads, idle gaps and GPU runtime do not automatically become human billable hours. Prioritize one defensible packet over launching more processing than the remaining budget can validate.

## 8. Training plan and research basis

No new training is necessary to run this demonstration. No newly trained model is claimed. Training is useful only after reviewing representative examples of tiny/occluded balls, confusing jersey digits, crossings and shot-release/outcome sequences. Existing 96 annotation seeds are unreviewed model proposals, not ground truth. Box detection, jersey OCR and event classification need different labels; one COCO box dataset will not teach assists or official fouls.

Group splits by game/possession rather than adjacent frames. Keep an untouched game/clip out of training and threshold selection. Start with a small memory-safe detector experiment and benchmark VRAM; gradient accumulation can reduce batch memory but does not guarantee a large model fits. Compare to the frozen baseline before changing presentation inputs.

Research supports this direction, with clear limits:

- [RF-DETR training documentation](https://rfdetr.roboflow.com/learn/train/) describes the COCO training/validation/test layout used by the guarded local training runner. Labels and split validation must come first.
- [Roboflow's basketball identification pipeline](https://roboflow.com/blog/identify-basketball-players) combines detection, tracking, team classification and jersey recognition. It is an architecture reference, not a measured result for our model or this GPU. Retain our working renderer while experimenting with identity inference separately.
- [Keyframe identification for jersey-number recognition](https://arxiv.org/abs/2309.06285) motivates selecting readable frames and using temporal information. Its reported results do not establish accuracy on this basketball film.
- [SportsMOT](https://github.com/MCG-NJU/SportsMOT) provides sports player-tracking data including basketball. It can help test tracking; it does not supply the complete ball, jersey, foul and statistical-event labels required here.

The practical pitch is a customizable, evidence-linked scouting workflow with a strong visual demonstration and measurable automation progress. Complete automatic box scores remain a development goal, not a completed feature.
