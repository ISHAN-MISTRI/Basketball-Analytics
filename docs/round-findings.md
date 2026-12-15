# France–Canada evaluation, December 16, 2026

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

1. Confirm the shot ledger frame by frame, including both free throws and replay exclusions.
2. Review identity hypotheses and identify track switches, then attach accepted player identities to accepted events.
3. Measure true missed/false events and identity/outcome correctness on a separate segment.
4. Improve the main failure category before expanding to longer/full-game coverage.
5. Keep unresolved report sections pending until the evidence supports them.

The cap applies to the round as a whole. Session elapsed time is not automatically a human timesheet or a claim for ten billable hours.

## Suggested client wording

“I’ve started checking France–Canada against the official records. The tracking and report workflow are useful, but the system still needs review to confirm the player and outcome for each event. I’ll show you what it gets right, where it misses, and what remains pending. Assists, fouls, substitutions and plus/minus will need more validation before I can promise reliable automatic results. I’m keeping this round within the agreed 10 hours.”
