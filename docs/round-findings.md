# France–Canada evaluation, December 16, 2026

## Updated client sample

The revised video now uses the accepted Serbia–Slovenia film-room layout at 1920×1080 and 25 FPS. It includes reviewed jersey/name intervals on both teams, a registered top-down court, approximate reviewed shot zones, cumulative player shooting cards and a final comparison slate. Unsupported close-up detections, including coaches, are suppressed. The map pauses when calibration fails physical checks.

All 18 shot decisions in the 362-second sample are now visually reviewed with official-reference assistance: 16 FG attempts, two missed FT attempts, nine field goals made and 19 points (Canada 6, France 13). Shooting counts are available for nine players with attempts, with separate zero-attempt rows for the remainder of the roster. All 312 reviewed shooting-field comparisons match the same-interval reference. Other statistics remain pending. This is review/reference-assisted agreement, not an independent or fully automatic accuracy claim.

The independent candidate pipeline now combines action poses, an additional basket-crop detector pass and ball/rim cues, while grouping duplicates and rejecting isolated one-frame cues. An internal diagnostic finds a temporal candidate for 15/18 reviewed events versus 10/18 in the earlier action-only baseline, with 27 proposals versus 38. These are development-sample temporal associations, not verified shooter/outcome precision. Raw predictions and reviewed corrections stay separate.

The original audit below is retained as the initial checkpoint.

The first deliverable is an honest development evaluation of the opening 362 seconds, not a completed automatic full-game statistical service. The official game ends Canada 76, France 97. The excerpt ends around Q1 05:30 with Canada 6, France 13. These scopes must stay separate.

## What works in this evaluation

- The existing RF-DETR checkpoint runs on the local GTX 1650. It produced 2,172 frozen video-only detection records at 6 sampled frames/second.
- The public source excerpt, input hashes, checkpoint hash, source timing and inference settings are recorded locally. Inference does not load official statistics.
- A local tracker and team-colour hypotheses work on both uniforms. Colour and identity errors remain visible in the review output.
- The original cut detector reset 197 times. A histogram-based cut check reduces resets to 36 on the same excerpt. This measures fewer resets, not proof of perfect identity tracking.
- Scoreboard OCR plus conservative temporal checks recovers the 6–13 end score, matching the same-interval official scoring reference. Missing-colon normalization and rejection of obscured/unsupported graphics are included.
- All 12 fully visible scoreboard observations in an 18-observation development audit are correct and temporally supported. This small, selected development audit is not a general accuracy claim.
- The 24-player official reference transcription passes per-player shooting arithmetic and team points checks. It remains separate from AI outputs.
- Three player reports follow Michael's retained report structure with four sentences in every section, source links and explicit pending judgments. They use official-reference assistance and selected film review, not automatic statistical attribution.

## What must be disclosed

The ball detector returns a ball-class box in roughly 55% of sampled frames. That is detection coverage, not validated ball accuracy or continuous ball tracking. The action model produces 38 review proposals against 18 official shot events in this interval, including two free throws. Proposals can be duplicate actions, jump-ball motions or other non-shots; they do not establish makes, misses, two/three-point value or the scorer. Complete automatic per-player statistics therefore remain unavailable, and the comparison CSVs retain missing AI values rather than false zeroes.

Jersey OCR creates roster-linked hypotheses from repeated readings. No hypothesis becomes a verified identity merely because several readings agree. Team switches, occlusion and tiny digits still need review. No automated identity-accuracy percentage is claimed.

The official play-by-play supplies the shot reference. Its video alignment is estimated from scoreboard clocks and can differ by a few seconds from the visual release. Preliminary one-to-one temporal matching is an internal development aid. It is not a held-out precision/recall benchmark. Free throws need distinct frame annotations because the game clock is frozen.

## What to offer Michael

Offer a review-assisted scouting workflow first: propose events from video, let the reviewer confirm player/outcome, compile accepted statistics, link every event to film and draft his six-section report. Keep official totals visibly labelled as reference data. Reliable automatic foul attribution, assists, substitutions and plus/minus need substantially more validation and often official context. Athletic and overall grades need scout judgment; exact physical measurements and professional projections are not reliable outputs from this broadcast.

No training is needed to test the existing detector. The next model-development step is a representative labelled set of missed balls, missed/false shot candidates, jerseys and cuts, followed by a separate held-out evaluation. Do not train or tune against the same examples used to advertise accuracy. Fine-tuning cost and performance on the 4 GB GPU have not yet been established.

## Next checkpoint inside the 10-hour cap

The excerpt shot ledger, free throws, replay exclusion and bounded identity review are complete for this sample. The next evaluation should measure missed/false events and identity/outcome correctness on a separate segment, then address the main failure category before expanding to longer/full-game coverage. No autonomous full-game completion is implied by the reviewed sample.
5. Keep unresolved report sections pending until the evidence supports them.

The cap applies to the round as a whole. Session elapsed time is not automatically a human timesheet or a claim for ten billable hours.

## Suggested client wording

“I’ve started checking France–Canada against the official records. The tracking and report workflow are useful, but the system still needs review to confirm the player and outcome for each event. I’ll show you what it gets right, where it misses, and what remains pending. Assists, fouls, substitutions and plus/minus will need more validation before I can promise reliable automatic results. I’m keeping this round within the agreed 10 hours.”
