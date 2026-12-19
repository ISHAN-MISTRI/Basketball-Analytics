# Full-analysis setup

## Windows

1. Install Python 3.12 and clone this repository.
2. Copy **Basketball-AI-models.zip** from the original project machine into the repository folder.
3. Double-click **Setup Full Analysis.cmd** and let it finish.
4. Double-click **Start Film Room.cmd**, open http://127.0.0.1:8780/ in Chrome, and keep the server window open.

Alternatively: `py -3.12 tools/setup_full_analysis.py --models "C:/path/to/Basketball-AI-models.zip"`.

## macOS (Apple Silicon) and Linux

Install Python 3.12, clone the repository and copy the same model ZIP into it. Run:

```bash
python3.12 tools/setup_full_analysis.py
sh start-film-room.sh
```

No environment activation is required. Subsequent package commands should use `.venv/bin/python` (Windows: `.venv\Scripts\python.exe`). Never copy a virtual environment between systems.

The new clean installation was tested on Windows x86-64 in CPU mode. Linux and Apple Silicon paths are provided but have not been tested on those machines. Intel macOS does not have wheels for the pinned Torch 2.6 stack; use a supported Windows/Linux machine instead.

## What the installer does

- Verifies the entire transfer bundle against the repository’s model hashes before replacing any installed weights. It extracts only known model paths, rejects unsafe paths and does not deserialize weight files during installation.
- Creates the local `.venv` and installs the application.
- Installs matching Torch 2.6.0 and torchvision 0.21.0 from the official PyTorch CPU/CUDA 12.6 index. On macOS it uses PyPI’s platform wheels.
- Chooses CUDA automatically only on supported x86-64 NVIDIA systems (compute capability 5.x–9.x); other hardware uses CPU. Newer architectures need a separately validated stack, so auto mode chooses CPU for them. Use `--device cpu` to force the CPU build, or `--device cuda` only on compatible NVIDIA hardware. System GPU drivers are not installed or changed.
- Installs the detector, tracking, OCR, pose and Word-export Python dependencies plus imageio-ffmpeg’s packaged executable.
- Checks FFmpeg execution, package availability, model hashes, Torch/torchvision operator compatibility and the usable execution device.

The main upload pipeline uses system FFmpeg if present, otherwise the packaged binary. It uses ffprobe metadata where available; otherwise OpenCV supplies validated frame-count/FPS metadata. Unreadable or indeterminate-duration files are rejected; unusually encoded/VFR containers may still require system ffprobe for authoritative metadata. Older archived CLI utilities may still require ffmpeg/ffprobe on PATH.

The first install needs internet and downloads several hundred MB; a CUDA build is larger. No cloud API key or new model training is required. The main saved demo still works with the lightweight installer from README and no models.

## The private model bundle

On the working source machine, use its installed Python:

```bash
python tools/setup_models.py --export outputs/model-transfer/Basketball-AI-models.zip
```

The ZIP contains only:

```text
manifest.json
checkpoint_best_ema.pth
yolo11n-pose.pt
easyocr/craft_mlt_25k.pth
easyocr/english_g2.pth
```

Transfer that one ZIP privately to the other computer. It stays ignored by Git. Importing does not trust an archive-supplied manifest; the checked-out manifest controls accepted file hashes. Keep the custom checkpoint’s redistribution and upstream licenses in mind before sharing the bundle beyond authorized machines. The custom detector cannot be reconstructed from source alone and has no public download configured.

To import manually: `python tools/setup_models.py --archive /path/to/Basketball-AI-models.zip`. The older `--source-dir` option still imports from a directory. Run `python tools/check_install.py --analysis` at any time using the environment Python.

## After setup

Start the app and analyse a short clip before a five-minute job. Working installation does not mean complete automatic basketball statistics: unresolved events, missing calibration, non-shooting detectors and the measured accuracy limits remain documented in README. CPU inference can be substantially slower than CUDA. The included five-minute demonstration retains reviewed labels and is separate from new-upload inference.

Set `BASKETBALL_DEMO_DIR` in your shell or pass `python -m basketball_ai --demo-dir /path/to/packet` to use a different saved packet. `.env.example` is documentation; .env files are not automatically loaded. New uploads/results stay in ignored `outputs/workspace/`.

Viewing shipped Word reports needs no Word installation. New report generation still requires an authorized report template; the original client template is not published. The optional Microsoft Word PDF renderer is Windows-only QA tooling.

## Troubleshooting

- Missing model ZIP: put it next to README or pass `--models` explicitly. Already verified installed models can be reused without the ZIP.
- Hash mismatch: transfer the original bundle again. Do not disable verification or substitute different weights.
- Missing Python launcher: use the installed Python 3.12 executable to run the setup script.
- CUDA/driver failure: rerun setup with `--device cpu`. No hardware/OS/GPU combination is guaranteed without testing it.
- FFmpeg unavailable: rerun full setup or install `imageio-ffmpeg==0.8.2` using the environment Python.
- Page/video stops: restart Start Film Room.cmd and keep its terminal open. Refresh Chrome.

Official dependency references: https://pytorch.org/get-started/previous-versions/ and https://github.com/imageio/imageio-ffmpeg .
