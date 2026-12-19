# Installation and portability

Use the root README quick start with Python 3.12. Minimal saved-demo mode uses Python’s standard library and the repository assets. It can serve the bundled video, tables and reports without torch, CUDA, Word, FFmpeg or any API key. Install editable (`pip install -e .`) from a complete checkout; an isolated wheel does not include the historical tools or external media.

## Full inference

Install FFmpeg using your OS package manager, then confirm `ffmpeg -version` and `ffprobe -version`. Install an appropriate PyTorch/torchvision build from the official PyTorch installer, then `python tools/setup_environment.py --analysis`. If the environment was already created, use its Python for the PyTorch installation. Do not copy a Windows virtual environment to another machine.

Model files must be in this layout:

```text
models/checkpoint_best_ema.pth
models/yolo11n-pose.pt
models/easyocr/craft_mlt_25k.pth
models/easyocr/english_g2.pth
```

Run `python tools/setup_models.py --source-dir /path/to/authorized/model-directory` with the environment Python; it searches recursively, verifies hashes before copying and refuses mismatches. Running without `--source-dir` checks installed files. The custom RF-DETR checkpoint cannot be reconstructed from this source alone: supply the trained weights separately after confirming redistribution rights. The manifest records its exact identity. Public pose/OCR sources and their licenses are also described there. The upload worker does not silently download missing models.

Use `python tools/check_install.py --analysis` before starting a new job. A missing model/dependency means the saved demo still works but new analysis cannot run. Source video and a roster are needed for named player output. The France–Canada profile only reuses identity metadata and the tested Q1 scoreboard crop, never full-game stats. CPU fallback exists but is not performance-equivalent to the tested CUDA setup; MPS is not implemented.

## Existing workstation compatibility

The application first uses an explicitly exported `BASKETBALL_DEMO_DIR`. Otherwise it keeps the original sibling `Friday Meeting - France Canada` packet if present; on a clean clone it uses `examples/france-canada`. New uploads live in `outputs/workspace/`. The server can also be started with `python -m basketball_ai --demo-dir /path/to/packet --port 8780`. `.env.example` documents the optional variable; .env files are not automatically loaded.

## Reports

Viewing/downloading the shipped Word files needs no Word installation. Generating new ones needs `pip install -e .[reports]` and an authorized copy of Michael’s supplied template passed explicitly to `tools/export_player_reports.py`. The original template is intentionally not published. The optional PowerShell PDF renderer requires installed Microsoft Word and only works on Windows; it is a QA helper, not a runtime dependency.

## Troubleshooting

- Page or video unavailable: keep the server terminal open, visit http://127.0.0.1:8780/ in Chrome and refresh. A saved page can remain visible after the server stops.
- Missing Python environment: run the platform-specific setup command from README. Start Film Room.cmd uses this repo’s .venv, never a sibling environment.
- Missing FFmpeg: add both executables to PATH and restart the server terminal.
- Missing model/dependency: use the checks above. Do not enter private API keys into this application; none are required.
- GPU memory pressure: process a shorter interval or run on CPU; five-minute clips are background jobs, not instant processing. No processing-time or 90% accuracy guarantee is made.

Only Windows CUDA inference has been exercised on the original machine. CI/fresh-checkout checks cover portable app behavior, not every OS/GPU/model combination.
