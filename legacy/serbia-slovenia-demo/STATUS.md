# Working sample status

## Latest: more player names and jerseys

The default video is `output/michael_jersey_names_sample.mp4`. It shows **10 distinct identities** in reviewed intervals, including five Slovenia and five Serbia players. The new Slovenia identities include #6 Leon Zdravkovic and #14 Bine Plut from readable jersey views; #1 Samed Grosic also uses the existing reference-assisted event review because the tiny numeral is less legible. Other names have longer supported intervals. Names are not assigned permanently to a track: one reused track can refer to different people at different times.

The implementation collects 252 representative views across 42 tracks, adds dense white-jersey evidence, and retains colour-isolated OCR proposals separately. The experimental OCR pass still produces many false 1/0 readings on tiny glyph fragments, logos and staff clothing; these proposals **are not automatically accepted**. The displayed identities come from 27 manually reviewed intervals with roster/reference help. No new automatic OCR accuracy claim is made. Recognition on unseen footage still needs better number crops and held-out digit/ownership evaluation.

`output/jersey_v5/identity_reviews.json` records approved intervals, methods and original evidence. `identity_review.html` groups evidence by player. At render time, contradictory strong team evidence suppresses a name, two boxes claiming the same player both lose that name, and reviewed coach/referee intervals are excluded. The sample removes 62 nonplayer label instances at render FPS. Existing tracking swaps and imperfect boxes remain; uncertain intervals keep T IDs.

On projected player samples, names increase from **1,379/8,527 (16.2%)** in v4 to **5,853/8,492 (68.9%)** in v5. These are repeated per-frame label counts, not independent recognition trials or an accuracy score. The small denominator change reflects reviewed nonplayer exclusions. Ten distinct identities appear somewhere in the clip; this does not mean ten players are identified continuously or simultaneously.

The court calibration and three selected reviewed shot events remain as in v4. `mapped_positions.json` and `player_positions.csv` include the new name assignments. Five identity tests check track reuse, conflicting interval reviews, pending proposals, duplicate-person labels and time-bounded staff exclusions. Video/provenance validation passes, with the same 41-second 25 FPS output and selected shot totals (3 attempts, 2 makes, 4 points). Reproduce with `.venv/Scripts/python.exe`: `tools/extract_jerseys_v5.py`, `tools/audit_white_numbers_v5.py`, optional `tools/recognize_jerseys_v5.py` for proposals, `tools/prepare_identities_v5.py`, `tools/render_meeting_sample.py --jersey-refined`, and `tools/validate_jersey_sample.py`.

## Latest: refined calibration and reviewed shot points

The default video is `output/michael_refined_court_sample.mp4`. The review page offers the new video, the previous court-map comparison, player coordinates, shot estimates and annotated shot-location evidence. Previous videos/caches are preserved.

Two additional reviewed calibration views (96.0 and 99.5 excerpt seconds) recover the midcourt pan and crowded half-court view. Additional floor-only SIFT/RANSAC registrations, same-scene bracketed interpolation limited to 0.75 seconds, and seven-frame point-space smoothing produce **474 valid calibrations out of 492** (96.3% overall; every wide-view analysis frame). The remaining 18 frames are the close-up at 111.50–112.92. During that cut the map shows gray last-known ghost markers and a prominent PAUSED label with snapshot age. No live coordinates are exported for paused frames. Smoothing is bounded to a 0.20 m correction at the reference image points; that bound is not a positional accuracy guarantee.

Three approximate circle-centre annotations excluded from calibration correspondences give image alignment errors of 8.5, 3.7 and 8.3 pixels. The first two previously had no calibration; the third is essentially unchanged. These are limited spot checks, not a measured full-court or metre-level accuracy benchmark. Availability is not accuracy.

Shot pins now use **manually reviewed floor support points near takeoff** at excerpt 81.0, 104.2 and 107.2 seconds. The current transformation places them at approximately (24.8, 4.6), (2.0, 6.2) and (2.4, 5.8) court metres. They are not airborne-ball projections or exact ball-release locations. Review tolerance radii are 0.91, 1.03 and 1.15 m, combining manually selected pixel tolerances with a minimum calibration allowance. The rings are not statistically calibrated confidence intervals. In particular, the crowded follow-up support point is partly occluded, and player attribution remains reference-assisted. The initial drive takeoff estimate can fall just outside the paint, unlike the earlier categorical paint shading.

`data/shot_location_reviews_v4.json` stores the manual annotations, approximate release windows and caveats; `output/court_v4/shot_locations.json` stores derived coordinates. The evidence page shows the selected pixel and tolerance rectangle. The counters are explicitly labeled **three selected reviewed events** (3 attempts, 2 makes, 4 points): other contested touches/attempts in the sequence have not been exhaustively audited, and official event-clock alignment remains approximate. Do not present these counters as every shot in the clip or as autonomous measurements.

Reproduce with `.venv/Scripts/python.exe`: `tools/improve_court_v4.py`, `tools/prepare_shot_points_v4.py`, `tools/render_meeting_sample.py --court-refined`, `tools/validate_refined_court.py`. The improvement pass uses the preserved v3 cache and the two new raw evidence frames. Nine existing geometry/counting tests and refined video/provenance validation pass. No model training was performed.

## Latest: court map and reviewed shot zones

The new default is `output/michael_court_map_sample.mp4`. It retains the 41-second, 25 FPS sample and adds a live full-court map, court-intersection overlays and a separate shot-zone chart. The tracking-only version is still available for comparison. `output/court_v3/player_positions.csv` exports approximate court-plane positions; `mapped_positions.json` includes per-frame availability and identity provenance.

Court calibration is **review-assisted**, not a trained semantic keypoint model. Three starting views use reviewed approximate lane/baseline/halfway intersections. Hough line intersections refine available anchors; floor-only SIFT matching and RANSAC estimate changing camera homographies. Short gaps may use forward/backward optical flow on floor features with another RANSAC homography, limited to one second from a direct registration. Close-ups and failed calibration withhold mapped positions. This uses a FIBA 28×15 m layout ([FIBA venue guide](https://www.venueguide.fiba.basketball/vanue-design)); calibration and tracking errors mean the exported coordinates are estimates, not validated metric measurements.

Yellow court rings show locally detected line intersections near expected landmarks. Cyan crosses show registered landmark projections with no detected intersection. Occluded landmarks are excluded. The detection searches depend on reviewed anchor identities and registration; this is not automatic semantic landmark discovery on arbitrary games. Player positions use the bottom center of each track box, so jumping players, truncated boxes, identity switches and overlapping athletes can produce position errors. The airborne ball is deliberately not mapped through the floor homography.

The three reviewed shooting events are shown as **paint zones**, not exact release-point pins. Their regions and source clips are recorded in `data/shot_locations.json`. Exact release frames and floor locations have not been verified accurately enough to claim precise shot coordinates. Outcomes and sample totals remain reviewed/reference-assisted (3 attempts, 2 makes, 4 points), with approximate timeline alignment inherited from the previous sample. No new autonomous shot-counting claim is made.

The final calibration cache has 422 valid frames out of 492: 289 direct registrations and 133 short floor-flow registrations; 70 frames are withheld. This is **85.8% availability, not accuracy**. Missing intervals are approximately 83.50–83.83, 95.58–96.67, 98.25–100.92 and the 111.50–112.92 close-up. The cache contains 984 local line-intersection observations, including repeat observations of the same court points. There is no independently labeled accuracy benchmark.

Reproduce with the existing `.venv/Scripts/python.exe`: `tools/calibrate_court.py`, `tools/refine_court_tracking.py`, `tools/render_meeting_sample.py --court-map`, then `tools/validate_court_sample.py`. Anchor evidence frames are in `output/court_v3/raw_*.jpg`; calibration overlays and validation results are in the same directory. Four geometry tests check projective round trips, court axes, out-of-bounds rejection and withholding interpolation across cuts/missing calibration. These tests do not establish landmark or meter-level accuracy. No GPU training or new dataset was needed for this review-assisted sample. General automatic calibration still requires broader labeled footage and held-out evaluation.

## Latest: both-team continuity sample

The default video is now `output/michael_continuity_sample.mp4` (41 seconds, 1680×960, 25 FPS). Both light and dark uniforms are displayed even when the jersey is unreadable; those labels use **T = local track ID**, never an invented jersey number. Seven distinct reviewed names appear in supported intervals, including visually confirmed Slovenia #5 Lovro Bolhar. The earlier video is retained for comparison.

The pipeline uses BoT-SORT with precomputed camera motion, person-class normalization, court/size filtering, resets at camera cuts, short bracketed gap filling and smoothed boxes. Interpolated positions improve appearance; they do not establish persistent identities. There are 44 local IDs across the clip, including cuts: fragmentation and occlusion swaps remain unresolved. This is not a measured identity-accuracy improvement over the previous tracker.

Ball recovery combines full-frame detections, local crops, independent court crops and forward/backward optical flow. Appearance, face, live-player and basket-context guards reduce background false positives. Solid rings represent detector/image tracking; dashed rings are short estimates. Predictions are limited to 0.17 seconds since support; interpolation spans at most 0.333 seconds between endpoints in the same camera scene. The stricter final pass has 109 detected, 25 image-tracked, 33 predicted, 36 interpolated and **289 unknown** frames out of 492 analysis frames. These are coverage categories, not accuracy metrics. The ball is still frequently missed, including some visible-ball moments; this version does not meet reliable continuous ball tracking. No model training was performed.

Shot totals remain **3 reviewed attempts, 2 makes, 4 points**, with video plus official play-by-play attribution. They are not autonomous counts and do not depend on the new ball path. `output/continuity_v2/meeting_sample.json` records rendered identities and provenance; `validation.json` records structural/video checks. The ball audit samples one frame per second and is not exhaustive accuracy evaluation.

To reproduce with the existing local environment: run `tools/ball_continuity.py`, `tools/botsort_continuity.py`, `tools/render_meeting_sample.py --continuity-v2`, then `tools/validate_continuity.py` using `.venv/Scripts/python.exe`. Crop detections and camera motion are already cached. The next substantive accuracy work is labeled footage of visible/occluded ball states and both teams' jerseys, held-out evaluation, and detector/identity tuning against those labels.

## Improved meeting sample

The current main output is `output/michael_reviewed_sample.mp4`: a 41-second, 1680×960 H.264 video at 25 FPS, played at normal speed. It covers excerpt seconds 75–116. The review page now opens this output by default and provides a download link.

The video shows six player names in approved intervals, observed ball markers, and running reviewed shot counts. Counts end at three attempts, two makes and four points: Andrej Lucic 1/1, Samed Grosic 0/1, Filip Petkovski 1/1. These are sample-only totals, reviewed against the footage and official play-by-play; they are not unattended AI counts.

Tracking now uses 12 FPS cached detections, normalized person classes, explicit close-up resets, and smoother rendering. Recognition uses several jersey views, ambiguity rejection, sponsor-logo/aspect filtering, team-and-roster constraints, and cyan-color localization for Slovenia's light front numbers. Machine proposals cover five distinct named players; Lucic's 7-versus-1 ambiguity was resolved in visual review. Names are only rendered within documented reviewed intervals; contradictory strong team evidence suppresses a label.

`data/identity_reviews.json` records identity sources and evidence images. `output/meeting_sample.json` records the accepted events and provenance. `output/identity_proposals.json` retains raw OCR votes. `output/shot_proposals.json` contains two temporal video-only proposals. The detector missed the putback, which review supplied as the third attempt. That remains an automation limitation, not a hidden correction.

Five focused tests pass for duplicate-event handling, pending/future events, miss-plus-putback counting, three-point arithmetic and conflicting identities. Video validation checks normal duration, sampled frame decoding, six rendered names, evidence files and final counts. These checks do not establish general model accuracy. No new model training was performed.

The older baseline findings below are retained as development history.

## Open the review sample

Open `index.html` or visit http://127.0.0.1:8765 while the local preview server is running. The page contains the official player reference, two evidence clips, three selected reference-assisted events, scout-note export and a separate unreviewed AI baseline.

## Completed

- Downloaded a 1080p/50 FPS Q4 excerpt from the client-supplied, publicly playable game. The requested range was 6270–6570 source seconds; the downloaded segment is 303.18 seconds due to stream/keyframe boundaries. Use reviewed game-clock alignment instead of assuming an exact source-to-excerpt offset.
- Transcribed 22 player rows from both visible FIBA box-score tables. Reconciled shooting splits, points, rebounds, assists, fouls, turnovers, steals and blocks to the official team totals, including team rebounds/turnovers.
- Prepared 16 selected Q4 reference events, all linked to valid team/jersey identities. These are imported official events, not model predictions.
- Created two playable H.264 evidence clips: Serbia's Q4 09:36 driving layup and Slovenia's Q4 09:12–09:08 second-chance sequence. Player attribution is reference-assisted, checked against sampled frames.
- Created a factual scouting draft and an interactive reference/review page. Tested team filtering, player selection, and playback of both evidence clips in the browser.
- Created an isolated Python 3.12/CUDA environment and verified a CUDA tensor allocation on the GTX 1650 (4 GB).
- Loaded the supplied basketball RF-DETR Small checkpoint through native RF-DETR 1.8.1, matching its recorded training package version. The original NBA pipeline remains unchanged.
- Built and ran a baseline with basketball detections, ByteTrack, color-based team estimates, ball tracking, roster-constrained OCR and unreviewed action proposals.
- `pip check` passed. Source scripts compiled. Reference consistency validation passed.

## Measured baseline and limitations

The latest run sampled 15 seconds at 4 FPS (60 inference frames), taking 22.43 seconds after model/OCR initialization. This is not a full-game benchmark or real-time performance guarantee.

No automatic player identity reached the current confirmation threshold. Tracking fragmented and team classification still made mistakes under overlap and changing body pose. One action candidate remained, without a validated shooting outcome. This is insufficient for automatic shooting totals. Model action classes must be treated as frame-level hints, not one counted event each.

The baseline video is a development asset. Use the reviewed clips/reference/report workflow for the current walkthrough and explain which parts are reference-assisted. Do not present the baseline as completed automatic player analytics.

## Next work before an automated meeting demonstration

1. Label a fixed short evaluation segment for actual player identities and shot events. Keep its reference separate from model output.
2. Improve association through panning and overlaps; constrain team/identity votes to stable track segments. Unreadable players remain unknown. Consider a reviewer-confirmed initial identity as a separate supported workflow.
3. Evaluate jersey crops and OCR recall independently. Broaden crop fallback and review corrections before deciding on OCR fine-tuning.
4. Add a temporal shot sequence detector using ball movement, rim proximity, release context and cooldowns. Review outcomes and replay handling. Preserve raw ball/rim evidence for each proposal.
5. Measure proposal precision, missed events and identity errors against the fixed reference. Expand to 60–90 seconds only after that baseline improves.
6. Add court calibration per camera shot if it improves the scouting demonstration. Never reuse the Warriors/Lakers fixed mapping on this game. Possession remains an estimate; exact dribbles, speed/distance and complete defensive grading remain outside the current sample.

## Training

No user dataset preparation is needed now. First determine whether the failure comes from detection, crop quality, temporal association or event logic. Training cannot repair all of those. If targeted labels and fine-tuning are justified, collect representative failures and a separate evaluation split. The 4 GB GPU supports tested inference; training feasibility needs its own benchmark or a larger GPU.

## Reproduce

From the parent project directory:

```powershell
python serbia-slovenia-demo/tools/prepare_reference.py
& './serbia-slovenia-demo/.venv/Scripts/python.exe' -u serbia-slovenia-demo/tools/analyze_excerpt.py --start 75 --duration 15 --fps 4 --ocr
python -m http.server 8765 --bind 127.0.0.1 --directory serbia-slovenia-demo
```

The AI pass writes `output/baseline_annotated.mp4` and `output/baseline_analysis.json`. Convert the MP4V video to H.264 as `output/baseline_preview.mp4` for browser playback. Existing preview clips are already converted.
# Presentation update — 2026-12-15

Latest client video: `output/michael_presentation_sample.mp4` (41 seconds, 25 FPS, 1920×1080, 1025 frames). Larger maps and separate player stat cards replace the old right/bottom panel layout. Analytical inputs are unchanged; ten reviewed player identities and three selected attempts remain in scope. Validation passed; four film crops differ from the v5 source by only 1.47–1.83 mean pixel levels after H.264 re-encoding.

Web workspace: `http://127.0.0.1:18765/`, served by `tools/serve_review.py` with MP4 range support. Film-first design, play navigation, presentation mode, player-reference filters and per-player notes have been browser checked. Notes remain in memory until exported. Artifacts, preview frames, source hash and validation are in `output/presentation_v6/`.

