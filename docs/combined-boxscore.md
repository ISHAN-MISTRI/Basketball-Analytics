# One player table and one all-stat CSV

The saved France–Canada project now defaults to **All player stats · combined overview** under **Player statistics**. All 24 roster players appear in one box score, with a single CSV download.

**PTS, FGM/FGA/FG%, 2PM/2PA/2P%, 3PM/3PA/3P%, FTM/FTA/FT%, OREB, DREB, REB, AST, TO, STL, BLK, PF, plus/minus and EFF** come from the retained **official full-game reference**. Using the same interval for these fields keeps the standard box-score totals internally scoped.

**DRIBBLES and POSSIBLE_DRIBBLES** are independent, partial AI estimates from **video [0,300) seconds**. Possible bounces are not counted as detected dribbles. Ten detected cycles have player attribution; three other detected cycles remain unattributed and are excluded from player rows. A blank player count remains unknown, not an assumed zero or a fabricated full-game total.

The table has a visible **Source / scope** column and clip-labelled dribble headers. The CSV repeats the exact source, scope and completeness metadata with every player so it remains interpretable when shared. Do not compute full-game dribble rates, shooting/dribble ratios or same-interval accuracy from these mixed-scope columns. The original AI-only, reviewed-clip and official-only views remain available separately.

Download **All player stats - combined box score.csv**, or the refreshed data ZIP. The original video, player names, 2D court, frozen automatic predictions and underlying source files are unchanged. No new detection accuracy is claimed by this consolidation.

## Reproduce

From the repository root with the tested environment active, choose a fresh output directory:

```powershell
python tools/export_combined_boxscore.py --official data/france-canada/official_full_game.json --roster outputs/france-canada/friday_clip_v2/inputs/roster.json --control outputs/france-canada/friday_clip_v3/control_01/possession_dribbles.json --output outputs/france-canada/combined_boxscore_new
```

The exporter requires matching identity metadata, an explicit full-game reference and an independent video-derived control run. Its manifest hashes all three inputs and records attributed/unattributed clip dribbles. It does not rewrite prediction files or read model data from a different game.
