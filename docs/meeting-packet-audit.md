# France–Canada meeting audit, 18 December 2026

The local app, 25 CSVs, both ZIP bundles and all 24 unchanged Word drafts have been checked together. Official standard statistics, reviewed five-minute shooting counts and partial automatic detections are internally aligned within their own scopes. The Word files match the previously visually inspected Microsoft Word PDF renders and the exact narratives displayed in the app. The preserved MP4 fully decodes: 300 seconds, 7,500 frames, 1920×1080 at 25 FPS. Its SHA-256 remains `0bf57e95da592bc48c339fb4fee0c73d288dc43c58bcd16e5d8752f53a8953b8`.

The audit found and corrected an older reviewed-shooting CSV that used blanks for players with no accepted shooting events while the canonical ledger export used zero counts. Its rows now match the canonical 16-event ledger. Stale meeting text claiming no Word drafts existed was corrected, the current app is linked, and the full archive still contains every Word document.

The accepted movie remains a historical presentation and its overlays are not newly recomputed values. Its older possession/dribble counters differ from current counts; the embedded /06:02 timer and 16 FG + 2 FT footer refer to the original six-minute render. The delivered five-minute interval contains 14 reviewed field-goal attempts and 2 free throws. A visible app note and the portable overview now explain this without changing the video, names, ball or court.

Current data: 18 automatic shot proposals, 14/16 time matches, 5/16 fully correct events, four extra predictions and two missed attempts. Control coverage is 32.1%; 13 detected dribbles include ten player-attributed and three unattributed, with 30 possible bounces separate. Official full-game points sum to CAN 76 / FRA 97; the reviewed clip contains CAN 6 / FRA 11. Automatic non-shooting counts and complete qualitative grades remain unfinished. This is suitable for a development-progress meeting, not a complete 90%-accurate automatic product.

## Recheck locally

With the app running at port 8780 and the tested environment active, run:

```powershell
python tools/audit_meeting_packet.py --packet '../Friday Meeting - France Canada' --url http://127.0.0.1:8780 --decode-video --output outputs/meeting_audit/recheck.json
```

The audit requires ffprobe/ffmpeg on PATH, reads frozen predictions without modifying them and exits nonzero on mismatches. It reaggregates event counts, checks shooting/rebound/EFF/percentage arithmetic, joins roster IDs, compares narrative source data and DOCX bodies, verifies all ZIP entries against their loose files, checks the portable viewer’s embedded datasets, and downloads live exports for byte comparison. Full detail stays under `outputs/meeting_audit/`; the handoff folder includes `Meeting audit summary.json` and `Friday meeting - Readiness.md`.

Browser checks confirmed four 24-row datasets, 24 additional-stat rows/four team rows, sixteen comparison rows, all 24 six-section scouting entries with matching Word links, and 24 Word/25 CSV exports. Timeline seeking was tested, playback reached readyState 4 without error and was left paused. All 116 software tests and the JavaScript syntax check pass. No model training, outside AI calls or timesheet changes were performed.
