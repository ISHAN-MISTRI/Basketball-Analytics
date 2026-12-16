# France–Canada: Friday demonstration checkpoint

The selected run improves the analysis without re-rendering the accepted presentation. The meeting packet is `../Friday Meeting - France Canada/`. Open `meeting.html` in Chrome for the overview or use the local event reviewer. The video remains the accepted five-minute prefix, including its reviewed display labels and court geometry. The new automatic counts are separate files, not replacement claims about the displayed reviewed statistics.

## Same five-minute comparison

Both columns cover decoded video **[0,300)** seconds. Reference shooting labels are the retained, previously reviewed and reference-assisted excerpt ledger. This is a development comparison, not an untouched test game.

| Measure | Previous | Selected run |
|---|---:|---:|
| Neural ball observation frames | 1,936 | 2,155 |
| Image-supported optical-flow frames | 202 | 192 |
| Eligible live-view control coverage | 28.3% | 32.1% |
| Detected dribble cycles | 10 | 13 |
| Detected dribbles with a player hypothesis | 2 | 8 |
| Shot proposals | 17 | 17 |
| Reference attempts | 16 | 16 |
| Timing matches within three seconds | 13 | 13 |
| Wrong proposals / missed reference attempts | 4 / 3 | 4 / 3 |
| Correct / wrong / unknown matched shooter | 4 / 1 / 8 | 5 / 0 / 8 |
| Correct / wrong / unknown matched outcome | 6 / 1 / 6 | 8 / 0 / 5 |
| Correct / wrong / unknown matched shot value | 9 / 1 / 3 | 12 / 1 / 0 |
| Correct shooter, outcome and value together | 2 / 16 | 3 / 16 |

Timing precision remains 76.5% and recall 81.3%. Zero wrong identities/outcomes in the thirteen matched attempts does not mean the whole output is error-free: eight matched shooters are unresolved, false proposals remain, and missed attempts still affect player totals. Dribble and possession accuracy have not been independently measured. More neural observations and more player hypotheses are not accuracy percentages. **The requested 90% automatic accuracy is not achieved.**

## Changes that ran locally

1. **Higher-resolution shot evidence.** `refine_shot_evidence.py` ran the existing local RF-DETR checkpoint on 1,397 automatically selected rim/release crops. A second 1,490-crop experiment inspected windows around video-scoreboard OCR changes. These produced 349 and 221 raw ball candidates, respectively; many are duplicates or are rejected. A score change selects where to inspect the film, never a scorer or a fabricated event.
2. **Measured ball recovery.** `fuse_clip_evidence.py` combines the raw detections with bounded optical-flow observations. Short gaps require neural boxes supported by same-scene endpoints. High arcs can use coherent multi-frame neural tracklets, with camera-relative motion and face exclusions, instead of the older low-court colour/height gate. Recovered coordinates come from measured boxes. Interpolated coordinates are not supplied as counting evidence. The final fusion recovers 139 previously unknown observations in total, including 15 airborne observations.
3. **Sharper jersey evidence.** `keyframe_jersey_ocr.py` selects the clearest neural number crops per automatic track/second. It reads original and contrast-normalized images, rejects conflicting or truncated digits and retains one vote per image. It produced 762 additional raw OCR readings. `tracked_identity` requires repeated agreement and continuously visible tracking before propagating a number, with a four-second maximum evidence gap. Cuts, missing tracks and overlapping same-team players prevent propagation. Identity predictions remain fallible.
4. **Shot ownership and outcomes.** Rim evidence from the previous miss can no longer become the next putback's arrival. Neural shooting-action evidence helps distinguish a shooter from a passer or rebounder. A later unresolved-team attempt competes for a scoreboard change, preventing automatic credit to an earlier named shooter. A stopped clock, calibrated free-throw-line position and measured ball contact can override a nearby under-basket player's association. A score change never supplies a player's identity.
5. **Clip-safe exports.** Possession intervals now end at the decoded clip boundary rather than a hard-coded six-minute end. Optional identity-evidence fields serialize safely across mixed CSV rows. The packet includes all 24 roster players, timestamped events, separate reference comparisons and scouting-evidence drafts. Unvalidated rebounds, fouls and other categories are not silently set to zero.

No new detector training was performed and model weights were not changed. This pass used local inference, OCR and temporal rules. New supervised training still requires reviewed labels and disjoint train/validation/test groups.

## Retained artifacts and reproduction

The complete experiment lives under `outputs/france-canada/friday_clip_v2/`:

| Artifact | Purpose |
|---|---|
| `inputs/` | Bounded, staged 300-second automatic inputs and identity-only roster |
| `shot_roi_02.jsonl`, `score_roi.jsonl` | New raw RF-DETR crop observations |
| `tracks_keyframe.json` | Automatic tracks plus additional raw OCR evidence |
| `extra_all.jsonl` | Merged raw ROI observations at the native timestamps |
| `ball_tracked_02.json` | Dense neural/flow ball path before recovery |
| `fused_04/` | Final aligned tracks, raw observations and ball paths |
| `proposals_wrist_03.json` | Refreshed video-only release proposals |
| `shooting_10/` | Selected frozen automatic shooting predictions |
| `control_baseline/`, `control_04/` | Same-interval old/new control comparison |
| `stat_candidates/` | Four non-shooting review candidates; excluded from totals |
| `isolation/` | Independent reproduction with unstaged project data blocked |

Earlier numbered runs are retained as experiments, including regressions. They are not overwritten to hide their results. The selected shooting SHA-256 is `0e3ab712b3a8d0965ea85a2c9977bd6eac7b2b56576e2e4c05c5ec75d06711bc`; selected control SHA-256 is `794b3c47747e4e04fdbc4cd40de31437c7f49c8d7850ba0310da49f70b1f7e91`. Input file hashes are stored with each run.

From the repository, use the existing ML environment and fresh output directories. The final shooting command is:

```powershell
python tools/predict_video_shooting.py --tracks outputs/france-canada/friday_clip_v2/fused_04/tracks.json --ball outputs/france-canada/friday_clip_v2/fused_04/ball.json --detections outputs/france-canada/friday_clip_v2/fused_04/detections.jsonl --scoreboard outputs/france-canada/friday_clip_v2/inputs/scoreboard.json --court outputs/france-canada/friday_clip_v2/inputs/court.json --roster outputs/france-canada/friday_clip_v2/inputs/roster.json --proposals outputs/france-canada/friday_clip_v2/proposals_wrist_03.json --causal-release --temporal-evidence --track-consensus --event-ownership --output outputs/france-canada/new-shot-run
```

Control uses `predict_ball_control.py` with the same tracks, scoreboard and roster, `fused_04/ball_dense.json`, `--temporal-control --track-consensus` and a fresh output directory. The new ROI, OCR, fusion, wrist-cue and packet tools each provide `--help`; their retained manifests identify exact inputs. Models and source film stay local and outside Git.

To open the latest packet through the review application from the workspace root:

```powershell
& './serbia-slovenia-demo/.venv/Scripts/python.exe' basketball-ai/tools/serve_clip_demo.py --demo 'Friday Meeting - France Canada' --port 8776
```

Then open `http://127.0.0.1:8776/meeting.html` in Chrome. The server is local to this computer. Share the video and `Data and reports.zip` with Michael; a localhost URL will not work on his computer.

## Validation and remaining work

Ninety software tests pass, including missed-shot/putback isolation, ambiguous score attribution, camera cuts, visible-track identity propagation, real-box gap recovery and high-arc motion. This count describes software checks, not 90% sports accuracy. Both selected prediction files reproduce byte-for-byte with access to unstaged project data blocked, including official/reference files. The source comparison runs separately after predictions are frozen.

The meeting copy's video SHA-256 is `0bf57e95da592bc48c339fb4fee0c73d288dc43c58bcd16e5d8752f53a8953b8`, identical to the accepted five-minute sharing file. The prior 7,500-frame lossless-master regression remains applicable because neither master nor its sharing copy was re-rendered in this pass.

The next priorities are independent dribble/control labels, the remaining unknown shooters, two-attempt putback sequences, replay rejection and free-throw identity evidence. Rebounds/assists/turnovers/steals/blocks remain review candidates, with four proposed actions in this run. Personal fouls, complete substitutions/lineups, reliable plus/minus and complete scouting evaluations are unfinished. The updated CSV scouting notes are evidence drafts, not new complete Word evaluations. The other two games have not been processed. The same ten-hour round cap applies; no human billable time is inferred from GPU runtime or tool activity.
