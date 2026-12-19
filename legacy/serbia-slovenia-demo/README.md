# Serbia–Slovenia sample for Michael

This is a separate working folder. The original NBA demo and client reports are unchanged.

The latest output is `output/michael_jersey_names_sample.mp4`. The 41-second sample shows ten distinct player names/jerseys in reviewed intervals across both teams, with names stopping when ownership is uncertain. The stable court map, paused close-up snapshot and reviewed takeoff-location estimates remain. Player-name evidence is at `output/jersey_v5/identity_review.html`; player coordinates are downloadable as CSV. This is a review-assisted sample, not fully automatic jersey recognition. Earlier videos remain available for comparison. See `STATUS.md` for validation and limitations.

## What the meeting sample will demonstrate

1. A short annotated segment with team labels, local tracks, verified roster identities where readable, and ball tracking.
2. A reviewed shooting-event timeline: timestamp, shooter, attempt type, outcome and supporting clip.
3. A player reference panel using the official full-game box score, separately labeled from video-derived sample counts.
4. A draft scouting summary supported by reviewed events and scout notes.

Possession is an estimate. Court mapping requires valid calibration per camera shot. Do not display exact speed, distance, full-game dribble totals or fabricated confidence percentages. Do not use the NBA demo's white/yellow team rules or fixed homography for this game.

## Data already prepared

- `data/official_players.csv`: 22 displayed player rows, keyed by team plus jersey.
- `data/source_manifest.json`: provenance, official score, team totals and caveats.
- `data/reference_events_q4.csv`: selected official Q4 events for alignment and checking, not model predictions. Video timestamps remain unset until reviewed.
- `data/reference.json`: validated generated payload.
- `index.html`: browser-based roster, official statistics and local film-review preview.

Run `python tools/prepare_reference.py` to check individual scoring arithmetic, identity uniqueness, field-goal splits, and reconciliation with official team totals (including team rebounds/turnovers). This is an internal consistency check, not independent verification of FIBA's record.

Open `index.html` directly, or run `python -m http.server 8765 --directory serbia-slovenia-demo` from the parent project directory and visit `http://localhost:8765`.

## Video and environment

The supplied YouTube page is publicly playable. Chapter metadata puts Q4 at video timestamp 6270 seconds (1:44:30). A five-minute excerpt has been downloaded at 1080p/50 FPS. Its measured length is 303.18 seconds due to stream/keyframe boundaries; source-to-excerpt alignment must be checked against the game clock.

GPU detected: NVIDIA GTX 1650, 4 GB VRAM. The default Python is 3.14 and lacks PyTorch/RF-DETR. A separate working Python 3.12 environment is at `.venv`; CUDA allocation and native checkpoint inference have passed. The default Python environment and original code are unchanged. See `STATUS.md` for measured results and remaining limitations.

## Training decision

No new training is needed to import names and official statistics or to build the review/export workflow. First evaluate the supplied basketball weights on representative frames. If detections fail, collect examples of the specific failure, label them, and keep a separate held-out evaluation set. Only then decide whether targeted fine-tuning is justified. Do not launch a full training job on the 4 GB GPU as the first step.

For jersey recognition, combine team + roster constraints + repeated readable views + manual correction. Do not force an unreadable number to the nearest roster entry. Ball occlusion and camera cuts must produce unknown/review states instead of silent identity assumptions.

## Presentation rule

Every metric must identify its source: official full-game statistic, AI-proposed sample event, or human-reviewed video event. The film-review preview and imported play-by-play are preparation assets. They are not evidence that video analysis has succeeded.
# Latest client presentation — layout v6

Open `output/michael_presentation_sample.mp4` for the 41-second, 1920×1080 client sample. It has larger live court and shot-location maps, clear team colors, readable selected-player cards, and explicit live/paused map states. The film, reviewed identities, coordinates and three selected-event counts come from v5; this pass changes presentation only.

The review page now puts film first, offers a Present button (Escape exits), three play shortcuts, player filters and scout notes. Official full-game totals remain separate from sample counts. Earlier layouts remain in the version selector; pre-redesign web files are backed up in `output/presentation_v6`.

Start the local server with `.venv/Scripts/python.exe tools/serve_review.py` from this directory, then open http://127.0.0.1:18765/. This server supports byte ranges so video seeking works. Use this instead of the older basic `http.server` command for reviewing plays.

Rebuild the video with `.venv/Scripts/python.exe tools/render_presentation_v6.py`. Validation in `output/presentation_v6/validation.json` checks dimensions, duration, source-data hash, retained event totals and four decoded film crops against v5. Browser checks covered playback/seek, presentation mode and Escape, player filtering, notes retention and version switching.

