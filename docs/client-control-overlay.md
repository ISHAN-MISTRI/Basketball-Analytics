# Possession and dribbles on the accepted client video

`tools/add_control_header.py` overlays two compact cards in previously unused header space (x726–1426, y12–96) on the accepted jersey-improved video. It does not rebuild or replace film, names, court calibration, shot markers, bottom player statistics or the final reviewed-statistics slate. The cards stop at 362 seconds so the existing ten-second end slate is untouched. It retains 1920×1080, 25 FPS and 372 seconds. Lossless H.264 preserves decoded pixels outside the added overlays.

Control inputs are the frozen video-derived `control_v1/run_02/possession_dribbles.json`, not official totals: 11 detected cycles, 32 possible bounces, four stopped-clock exclusions; 21.9% eligible live-view control coverage. Canada has 21.733 seconds of observed control and France 18.400; 143.533 eligible seconds are unresolved. These are incomplete visible-controller observations, not full team possession shares. Counts update only when their decision evidence is available. No dribble is reassigned to a named player based on the reviewed presentation. See [the inference logic and limitations](possession-dribbles.md).

The additional jersey pass, `supplement_display_jerseys.py`, is **review-assisted display context**: a wide single-digit OCR reading may bypass the strict aspect-ratio rejection only when confidence is at least 0.90 and an existing reviewed identity with the same player and local track is within two seconds. Conflicting reviewed context abstains. Normal repeated-frame consensus and partial-digit conflict rejection still apply. Old display intervals have precedence; new names remain marked `?`. This does not introduce manually assigned identities or change statistical attribution. The retained inputs yielded 16 additional subtitle events (including Canada #2); it is a small improvement, not complete jersey recognition.

Reproduce with the working Python environment from this repository, using fresh output paths:

```powershell
python tools/supplement_display_jerseys.py --observations outputs/france-canada/jersey_display_v2/jersey_labels.json --reviewed outputs/france-canada/verified/identity_intervals.json --existing-labels outputs/france-canada/jersey_display_v4/jersey_labels.json --output outputs/france-canada/client_control_v1
python tools/overlay_jersey_labels.py --video ../france_canada_improved_jerseys.mp4 --labels outputs/france-canada/client_control_v1/jersey_labels.json --tracks outputs/france-canada/presentation_v3/refined_tracks.json --reviewed outputs/france-canada/client_control_v1/protected_identities.json --roster outputs/france-canada/automatic_v1/roster_identity_only.json --output outputs/france-canada/client_control_v1/extra_labels.mp4 --prepare-only
python tools/add_control_header.py --video ../france_canada_improved_jerseys.mp4 --control outputs/france-canada/control_v1/run_02/possession_dribbles.json --extra-ass outputs/france-canada/client_control_v1/extra_labels.ass --output outputs/france-canada/client_control_v1/France-Canada-Client-Control.mp4
python -m unittest discover -s tests -v
```

The overlay tools support `--prepare-only` for inspecting their ASS subtitles/manifests without encoding a video. Frozen input/checkpoint hashes remain in the counting run and overlay manifests. Forty-two software tests cover the combined project, including uncertain control, separate counts, stopped clock, and local identity context. These tests do not establish event or jersey accuracy. No model training or additional billable time is inferred from processing runtime.
