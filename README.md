# Basketball AI review pipeline

Reusable, auditable video analysis for Michael's scouting workflow. Current version is a development baseline requiring human review. The earlier Serbia–Slovenia sample is preserved in its original folder.

## Layout

- `src/basketball_ai/`: reusable inference and evidence/statistics logic.
- `config/`: per-game configuration; local machine paths stay untracked.
- `tools/`: media preparation and review/export utilities.
- `tests/`: evidence, counting and comparison-scope tests.
- `models/manifest.json`: required model identity and acquisition/handoff notes.
- `docs/requirements.md`: feature-by-feature feasibility and the 10-hour round ceiling.
- `data/<game>/`: local source media/reference; never committed.
- `outputs/<game>/<run>/`: cached model predictions, audit evidence, comparison and deliverables; never committed.

## Environment

Use Python 3.12. The tested local CUDA environment is currently the sibling `serbia-slovenia-demo/.venv` and GTX 1650 (4 GB). PyTorch CUDA installation is separate from this package. FFmpeg must be on PATH. Pin the actual tested package versions in `environment-lock.txt` before handing off an environment.

For a fresh environment, install a compatible PyTorch build from its official index, then `python -m pip install -e .[download]`. Model checkpoints must be supplied separately and match the model manifest. No paid cloud service or automatic model training is required for the initial evaluation.

```powershell
$env:PYTHONPATH = "$PWD/src"
& '../serbia-slovenia-demo/.venv/Scripts/python.exe' -m basketball_ai.cli doctor --weights '../basketball-ai-v2/basketball_analytics/checkpoint_best_ema.pth'
& '../serbia-slovenia-demo/.venv/Scripts/python.exe' -m unittest discover -s tests -v
```

Example inference (use a decoded local video and valid interval):

```powershell
python -m basketball_ai.cli detect --video data/france-canada/q1_opening.mp4 --duration 120 --fps 6 --weights models/checkpoint_best_ema.pth --output outputs/france-canada/baseline
```

Inference has no box-score input. Metadata records source/checkpoint hashes, interval, cadence and threshold. A run refuses to resume against changed settings. Pending values remain null rather than pretending to be measured zeroes. See the requirements document before interpreting metrics.

## Sharing

Only this curated repository is intended for code review. Do not share the surrounding personal workspace or older scratch repository wholesale. Exclude source video, private correspondence, financial details, credentials, caches, environments and model weights from Git. Model/data redistribution rights need to be confirmed before distributing those files. No repository has been published or access granted.

## Current France–Canada results

Open `outputs/france-canada/France Canada - Review Summary.html` in Chrome. It links the tracking baseline, comparison CSVs, action review gallery and the three-page Word draft. See `docs/round-findings.md` for the feasibility assessment and honest client wording. This is a 362-second development evaluation, not a completed full-game automatic statistical report.

The local model binaries are now centralized under `models/`: the RF-DETR checkpoint and `easyocr/` detector/recognizer. They match the SHA-256 values in the manifest and remain excluded from Git. The working Python environment remains the sibling `.venv`; do not copy that environment into a source checkout.

## Reproduce review and evaluation

The following commands assume this repository is the working directory and the package is installed in the selected Python environment. Prefer `python -m basketball_ai.cli` on Windows; endpoint application control may block newly generated console-script EXE wrappers.

```powershell
python -m basketball_ai.cli doctor --weights models/checkpoint_best_ema.pth
python -m basketball_ai.cli detect --video data/france-canada/q1_opening.mp4 --duration 362 --fps 6 --weights models/checkpoint_best_ema.pth --output outputs/france-canada/baseline
python tools/build_review.py --video data/france-canada/q1_opening.mp4 --run outputs/france-canada/baseline --output outputs/france-canada/review_v2
python tools/scoreboard_ocr.py --video data/france-canada/q1_opening.mp4 --models models/easyocr --output outputs/france-canada/scoreboard_v2
python tools/jersey_ocr.py --video data/france-canada/q1_opening.mp4 --detections outputs/france-canada/baseline/detections.jsonl --tracks outputs/france-canada/review_v2/tracks.jsonl --roster data/france-canada/roster.json --models models/easyocr --output outputs/france-canada/jersey
python tools/evaluate_excerpt.py --data data/france-canada --run outputs/france-canada/review_v2 --scoreboard outputs/france-canada/scoreboard_v2/scoreboard_observations.json --output outputs/france-canada/evaluation
python tools/build_summary.py --data data/france-canada --output outputs/france-canada
python -m unittest discover -s tests -v
```

The review/evaluation tools depend on separately captured, local reference files. Capture and validate those through `export_reference.py`; never send them into raw detector inference. The roster contains names/numbers only. Frame-level shot annotations, verified identities and game-specific court calibration are still pending. A movie with smooth boxes is not evidence of correct statistical attribution.

For Word export, install `.[reports]` or use the bundled document Python environment containing `lxml`. Supply the retained client template explicitly with `tools/export_word.py --template ... --content ... --output ...`; private templates are not in Git. Export checks sentence counts and preserves all package parts except the document body and source-link relationships. Final pagination was rendered with installed Microsoft Word and checked page by page.

## Validation and development

Nine unit tests cover evidence counting, duplicate rejection, unknown values, comparison scopes, replay/score reversals and game-clock normalization. The GPU detector and full local review pipeline were also run on the game excerpt. These checks establish software behavior; they do not establish basketball event accuracy. No model training or held-out model-accuracy claim has been performed.

The copied detector checkpoint also passed a separate one-frame CUDA inference smoke check with a new empty Hugging Face cache and both Hugging Face/Transformers offline modes enabled. The existing trained checkpoint did not need an additional model download for that check.

`environment-lock.txt` records the tested ML environment. Install the specified CUDA PyTorch wheels from the official PyTorch index before using the lock file on another machine. Document-export packages belong to the optional reports environment. Source formatting uses Black 25.1.0; development tool binaries are untracked.
