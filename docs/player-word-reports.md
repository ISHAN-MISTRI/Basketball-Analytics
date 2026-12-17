# Player Word reports

The saved France–Canada project now has 24 single-page Word drafts, one per roster player, based on the supplied `Kruz McClure - Depaul - 10232026.docx` template. In **Scouting reports**, choose a player and select **Player Word report**, or download **All 24 Word reports** as a ZIP. The same documents are listed in **Files & exports** and included in the general data bundle.

Each report contains Michael’s six sections, with four authored sentences per section except Shooting, which has five. The app displays the same narrative as the Word file. Full-game official statistics, reviewed five-minute shooting observations and partial automatic dribble estimates remain clearly scoped. Physical measurements, detailed technique and overall grades remain pending where the available evidence cannot support them. No complete automatic scouting or 90% accuracy is asserted. The accepted video, jersey/name annotations, ball tracking and 2D positions are untouched.

## Generation and validation

`src/basketball_ai/player_reports.py` produces evidence-bounded narrative from the existing roster, official reference, reviewed shooting ledger and independent control results. `tools/export_player_reports.py` fills a copy of the original DOCX package using lxml (`pip install -e .[reports]`). Every template part is preserved byte for byte except the document body, new source hyperlink relationships and document properties. Original source documents are never overwritten. Export requires a new output directory.

Pass `--template`, `--official`, `--roster`, `--reviewed`, `--shot-descriptions`, `--control`, `--provenance`, `--output` and optionally `--report-date`. The paths and scopes are recorded in the generated manifest through input hashes. Outputs include 24 DOCXs, a narrative CSV/JSON, a per-player download manifest and a ZIP.

`tools/render_word_reports.ps1 -DocumentRoot <reports> -RenderRoot <new-render-directory>` exports local copies to PDF using installed Microsoft Word. All 24 final pages were rendered, visually reviewed and checked for clipping, spacing and heading flow. All are one page. The generated package parts, roster IDs, source hashes, section content and 4–6 sentence limits were also checked before publication. PDF renders are internal QA artifacts, not included in the client download ZIP.

The backend allows DOCX downloads with Word MIME types and attachment headers while retaining existing basename, private-file and local-host guards. Other uploaded projects without generated reports have no report buttons or borrowed France–Canada documents. Tests cover sentence bounds, interval scope, unsupported judgments, DOCX delivery and project isolation; the complete suite passes 116 tests.

Current local artifacts: `outputs/player_reports_v3/`; verified downloads are published in `../Friday Meeting - France Canada/`. No model training, rerender of accepted footage, or timesheet change was performed.
