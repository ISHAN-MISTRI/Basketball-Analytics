# Rebounds, playmaking and defensive reference statistics

Open **Additional stats** in the local Film Room application. The France–Canada project now includes all 24 players' **OREB, DREB, REB, AST, TO, STL, BLK and PF** from the retained official full-game box-score transcription. Filter by team or player; the four summary cards sum only the selected players. These are full-game reference counts, not automatic detections or five-minute clip totals.

Team/bench entries are kept in separate rows. For example, Canada's three unassigned offensive rebounds and one unassigned defensive rebound are not credited to any player. A missing field in a captured team row stays blank, rather than being assumed zero. The player table preserves the existing identity roster, and the accepted video, labels and 2D court are unchanged.

The scouting page also shows a separate **Full-game official context** strip for the selected player. It does not replace the six scouting sections or invent qualitative judgments.

## Downloads

- **Official player additional stats - full game.csv**: 24 player rows with all eight counts and explicit source/scope metadata.
- **Official team additional stats - full game.csv**: player sums and separate unassigned team/bench rows.
- **Clip vs full-game non-shooting stats.csv**: the official counts in `official_full_game_*` columns; unverified `AI_clip_*` and `reviewed_clip_*` fields remain blank. Different time scopes must not be subtracted as an accuracy comparison.
- The existing official full-game box-score CSV still includes shooting, plus/minus and efficiency. The data ZIP includes the new exports.

No timestamped rebound/assist/foul events are created from aggregate box scores, because those tables do not establish when the actions happened in the clip. Dribble counts, court calibration and automatic shot accuracy are unchanged.

## Reproduce

From the repository root with the tested environment active, choose a fresh output directory:

```powershell
python tools/export_additional_stats.py --official data/france-canada/official_full_game.json --roster outputs/france-canada/friday_clip_v2/inputs/roster.json --provenance data/france-canada/reference_provenance.json --output outputs/france-canada/additional_stats_new
```

Validation requires the same roster IDs, nonnegative integer counts and `OREB + DREB = REB` for each player. The manifest hashes the official reference, identity roster and capture provenance. Tests cover scope rejection, missing counts, duplicate roster entries and separation of team rebounds from player rebounds. No official values enter frozen automatic predictions.
