# -*- coding: utf-8 -*-
"""
05_jersey_classifier_ocr.py
============================
Step 4 of the Basketball AI Analytics Pipeline.

What this script does
---------------------
1. Loads the trained RFDETR model (checkpoint_best_ema.pth).
2. Processes a basketball video frame-by-frame.
3. Detects players (class 0) AND jersey numbers (class 4) in each frame.
4. Tracks players across frames with ByteTrack (stable IDs).
5. Links jersey number detections to players using IoS matching.
6. Builds a per-player consensus using EasyOCR (majority-vote + locking).
7. Outputs a fully annotated video showing:
     - Bounding boxes for players
     - Jersey number labels  (#23, #30, etc.)
     - Team colour tints (once TeamClassifier is fitted on first frames)

How to run
----------
    # Quick test (300 frames)
    python basketball_analytics/05_jersey_classifier_ocr.py

    # Full video + custom paths
    python basketball_analytics/05_jersey_classifier_ocr.py \
        --video   basketball_analytics/stephcurryvideo.mp4 \
        --weights basketball_analytics/checkpoint_best_ema.pth \
        --output  annotated_jersey_output.mp4 \
        --max-frames 0

    # Use VLM reader instead of EasyOCR (requires fine-tuned LoRA model)
    python basketball_analytics/05_jersey_classifier_ocr.py \
        --vlm-model basketball_analytics/models/lora_model_basketball_ocr

Dependencies (see requirements.txt)
------------------------------------
    pip install rfdetr supervision easyocr opencv-python numpy pillow \
                transformers umap-learn scikit-learn torch torchvision
"""

from __future__ import annotations

import os
import sys

# --- Disable TensorFlow in HuggingFace transformers to prevent Windows DLL / AppControl crashes ---
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# --- Fix torchao version mismatch crash inside transformers ---
try:
    import torchao.quantization
    if not hasattr(torchao.quantization, "Int4WeightOnlyConfig"):
        class DummyInt4WeightOnlyConfig:
            pass
        torchao.quantization.Int4WeightOnlyConfig = getattr(
            torchao.quantization, "Int4WeightOnlyQuantizer", DummyInt4WeightOnlyConfig
        )
except Exception:
    pass

# --- CRITICAL: Import torch and rfdetr FIRST to prevent C-level DLL collision crashes on Windows ---
import torch
try:
    import rfdetr
    from rfdetr import RFDETRLarge
except ImportError:
    pass

import argparse
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Ensure src/ is importable when run from the project root
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent          # basketball_analytics/
_SRC  = _HERE / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
from detection.detector import (       # noqa: E402
    BasketballDetector,
    match_jerseys_to_players,
    PLAYER_CLASS_IDS,
    JERSEY_CLASS_IDS,
    CLASS_NAMES,
)
from ocr.jersey_reader import (        # noqa: E402
    JerseyOCRReader,
    VLMJerseyReader,
)
from tracking.sam2_tracker import ByteTrackWrapper  # noqa: E402
from clustering.team_classifier import TeamClassifier  # noqa: E402

import supervision as sv               # noqa: E402

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Colour palette for team visualisation
# ---------------------------------------------------------------------------
TEAM_COLORS = {
    -1: sv.Color(r=200, g=200, b=200),   # unclassified → grey
     0: sv.Color(r=85,  g=85,  b=255),   # Team 0 → blue (e.g. Warriors)
     1: sv.Color(r=255, g=85,  b=85),    # Team 1 → red  (e.g. Lakers)
}

# ---------------------------------------------------------------------------
# Annotation helpers
# ---------------------------------------------------------------------------

def _build_label(
    tracker_id: int,
    jersey_number: str,
    team_id: int,
    team_name: str,
) -> str:
    """Compose a display label for a tracked player."""
    num_str = f"#{jersey_number}" if jersey_number else "??"
    return f"{num_str} | {team_name} | ID:{tracker_id}"


def _draw_team_border(
    frame: np.ndarray,
    bbox: np.ndarray,
    team_id: int,
    thickness: int = 3,
) -> np.ndarray:
    """Draw a coloured border around a player bbox to indicate team."""
    color = TEAM_COLORS.get(team_id, TEAM_COLORS[-1])
    x1, y1, x2, y2 = map(int, bbox)
    cv2.rectangle(
        frame,
        (x1, y1), (x2, y2),
        (color.b, color.g, color.r),   # OpenCV is BGR
        thickness,
    )
    return frame


# ---------------------------------------------------------------------------
# Main pipeline class
# ---------------------------------------------------------------------------

class JerseyClassifierPipeline:
    """
    End-to-end Step 4 pipeline: Detection → Tracking → OCR → Annotation.

    Parameters
    ----------
    weights_path : str | Path
        Path to checkpoint_best_ema.pth (RFDETR).
    confidence_threshold : float
        RFDETR detection confidence cutoff.
    ocr_interval : int
        Run OCR only every N frames per player (performance trade-off).
    max_frames : int
        Stop after this many frames.  0 = process entire video.
    vlm_model_path : str | None
        If set, use VLMJerseyReader instead of EasyOCR.
    team_fit_frames : int
        Number of frames to collect player crops before fitting TeamClassifier.
    team_names : dict | None
        Override team display names, e.g. {0: "Lakers", 1: "Warriors"}.
    """

    def __init__(
        self,
        weights_path: str | Path,
        confidence_threshold: float = 0.35,
        ocr_interval: int = 15,
        max_frames: int = 300,
        vlm_model_path: Optional[str] = None,
        team_fit_frames: int = 120,
        team_names: Optional[dict] = None,
        device: str = "auto",
    ) -> None:
        self.weights_path        = Path(weights_path)
        self.confidence_threshold = confidence_threshold
        self.ocr_interval        = ocr_interval
        self.max_frames          = max_frames
        self.vlm_model_path      = vlm_model_path
        self.team_fit_frames     = team_fit_frames
        self.device              = device

        print("\n" + "=" * 60, flush=True)
        print("  Basketball AI — Step 4: Jersey Classifier & OCR", flush=True)
        print("=" * 60, flush=True)

        # -------- Load detector --------
        print("[Pipeline] Step 1/4: Loading RFDETR detector ...", flush=True)
        self.detector = BasketballDetector(
            weights_path=self.weights_path,
            confidence_threshold=self.confidence_threshold,
            device=self.device,
        )

        # -------- Load tracker --------
        print("[Pipeline] Step 2/4: Initialising tracker ...", flush=True)
        self.tracker = ByteTrackWrapper()

        # -------- Load OCR reader --------
        print("[Pipeline] Step 3/4: Loading OCR reader ...", flush=True)
        if vlm_model_path:
            print(f"[Pipeline] Using fine-tuned VLM from: {vlm_model_path}", flush=True)
            self.ocr_reader = VLMJerseyReader(vlm_model_path)
        else:
            print("[Pipeline] Using EasyOCR (no VLM model path given)", flush=True)
            self.ocr_reader = JerseyOCRReader(gpu=False)  # EasyOCR uses CPU by default

        # -------- Team classifier --------
        print("[Pipeline] Step 4/4: Loading team classifier ...", flush=True)
        try:
            self.team_classifier = TeamClassifier(
                device="cpu",  # SigLIP runs fine on CPU
                team_names=team_names or {0: "Team A", 1: "Team B"},
            )
        except Exception as e:
            print(f"[Pipeline] TeamClassifier failed to load ({e}). Team colours disabled.", flush=True)
            self.team_classifier = None
        self._team_fit_crops: list = []
        self._team_ids: dict = {}           # tracker_id → team_id
        self._team_classifier_ready = False

        print("[Pipeline] All models loaded. Ready.\n", flush=True)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(
        self,
        source_video_path: str | Path,
        output_video_path: str | Path,
    ) -> None:
        """Process the video and write the annotated output."""
        source = Path(source_video_path)
        output = Path(output_video_path)

        if not source.exists():
            raise FileNotFoundError(f"Source video not found: {source}")

        video_info = sv.VideoInfo.from_video_path(str(source))
        total_frames = video_info.total_frames
        limit = self.max_frames if self.max_frames > 0 else total_frames

        print(f"\n[Pipeline] Input : {source}")
        print(f"[Pipeline] Output: {output}")
        print(f"[Pipeline] Resolution: {video_info.width}×{video_info.height} "
              f"@ {video_info.fps:.1f} fps")
        print(f"[Pipeline] Processing {min(limit, total_frames)} / "
              f"{total_frames} frames\n")

        # Annotators
        box_annotator   = sv.BoxAnnotator(thickness=2)
        label_annotator = sv.LabelAnnotator(text_scale=0.45, text_thickness=1)

        start_time = time.time()

        with sv.VideoSink(str(output), video_info=video_info) as sink:
            frame_gen = sv.get_video_frames_generator(str(source))

            for frame_idx, frame in enumerate(frame_gen):
                if frame_idx >= limit:
                    print(f"\n[Pipeline] Frame limit ({limit}) reached. Done.")
                    break

                # ------ Detection (single forward pass) ------
                all_dets = self.detector.predict(frame)

                # Split into player and jersey-number detections
                player_dets  = BasketballDetector._filter_by_class(all_dets, PLAYER_CLASS_IDS)
                jersey_dets  = BasketballDetector._filter_by_class(all_dets, JERSEY_CLASS_IDS)

                # ------ Tracking ------
                tracked = self.tracker.update(player_dets, frame)

                if len(tracked) == 0:
                    sink.write_frame(frame)
                    continue

                # ------ Team classification fitting phase ------
                if self.team_classifier and not self._team_classifier_ready and frame_idx < self.team_fit_frames:
                    for bbox in tracked.xyxy:
                        x1, y1, x2, y2 = map(int, bbox)
                        crop = frame[max(0,y1):min(frame.shape[0],y2),
                                     max(0,x1):min(frame.shape[1],x2)]
                        if crop.size > 0:
                            self._team_fit_crops.append(crop)

                elif self.team_classifier and not self._team_classifier_ready and len(self._team_fit_crops) >= 20:
                    self.team_classifier.fit(self._team_fit_crops)
                    self._team_classifier_ready = True
                    self._team_fit_crops.clear()
                    print(f"[Pipeline] TeamClassifier fitted at frame {frame_idx}.", flush=True)

                # ------ Jersey matching via IoS ------
                jersey_matches = match_jerseys_to_players(
                    jersey_detections=jersey_dets,
                    player_detections=tracked,
                    ios_threshold=0.5,
                )
                # jersey_matches: {tracker_id: jersey_bbox}

                # ------ OCR + Label building ------
                labels: list = []
                ocr_triggered = False   # limit to 1 OCR call per frame (GPU safety)

                for i in range(len(tracked)):
                    bbox       = tracked.xyxy[i]
                    tracker_id = int(tracked.tracker_id[i])

                    # --- Team ID ---
                    if self.team_classifier and tracker_id not in self._team_ids and self._team_classifier_ready:
                        x1, y1, x2, y2 = map(int, bbox)
                        crop = frame[max(0,y1):min(frame.shape[0],y2),
                                     max(0,x1):min(frame.shape[1],x2)]
                        if crop.size > 0:
                            self._team_ids[tracker_id] = (
                                self.team_classifier.predict(crop)
                            )
                    team_id   = self._team_ids.get(tracker_id, -1)
                    team_name = self.team_classifier.team_name(team_id) if self.team_classifier else "Unknown"

                    # --- OCR (locked fast-path) ---
                    jersey_number = self.ocr_reader.get_locked(tracker_id) or ""

                    if not jersey_number and not ocr_triggered:
                        # Only run OCR every ocr_interval frames per player
                        if (
                            not self.ocr_reader.is_locked(tracker_id)
                            and frame_idx % self.ocr_interval == 0
                        ):
                            # Get player crop
                            x1, y1, x2, y2 = map(int, bbox)
                            player_crop = frame[
                                max(0, y1):min(frame.shape[0], y2),
                                max(0, x1):min(frame.shape[1], x2),
                            ]

                            # Prefer the tighter jersey-number crop from class 4
                            jersey_crop = None
                            if tracker_id in jersey_matches:
                                jx1, jy1, jx2, jy2 = map(int, jersey_matches[tracker_id])
                                jersey_crop = frame[
                                    max(0, jy1):min(frame.shape[0], jy2),
                                    max(0, jx1):min(frame.shape[1], jx2),
                                ]
                                if jersey_crop.size == 0:
                                    jersey_crop = None

                            if player_crop.size > 0:
                                jersey_number = self.ocr_reader.read(
                                    bgr_crop=player_crop,
                                    tracker_id=tracker_id,
                                    jersey_crop=jersey_crop,
                                )
                                ocr_triggered = True

                    labels.append(
                        _build_label(tracker_id, jersey_number, team_id, team_name)
                    )

                # ------ Draw team borders ------
                annotated = frame.copy()
                for i in range(len(tracked)):
                    team_id = self._team_ids.get(int(tracked.tracker_id[i]), -1)
                    annotated = _draw_team_border(annotated, tracked.xyxy[i], team_id)

                # ------ Draw boxes and labels ------
                annotated = box_annotator.annotate(
                    scene=annotated, detections=tracked
                )
                annotated = label_annotator.annotate(
                    scene=annotated,
                    detections=tracked,
                    labels=labels,
                )

                # ------ Also draw jersey-number detection boxes (magenta) ------
                if len(jersey_dets) > 0:
                    for jbox in jersey_dets.xyxy:
                        jx1, jy1, jx2, jy2 = map(int, jbox)
                        cv2.rectangle(
                            annotated,
                            (jx1, jy1), (jx2, jy2),
                            (255, 0, 255),  # magenta
                            1,
                        )

                sink.write_frame(annotated)

                # ------ Progress report ------
                if frame_idx % 30 == 0:
                    elapsed = time.time() - start_time
                    fps_actual = (frame_idx + 1) / max(elapsed, 0.001)
                    locked = sum(
                        1 for k in tracked.tracker_id
                        if self.ocr_reader.is_locked(int(k))
                    ) if tracked.tracker_id is not None else 0
                    print(
                        f"  Frame {frame_idx:4d}/{limit} | "
                        f"Players: {len(tracked):2d} | "
                        f"Jersey boxes: {len(jersey_dets):2d} | "
                        f"Locked IDs: {locked} | "
                        f"{fps_actual:.1f} FPS"
                    )

        elapsed_total = time.time() - start_time
        print(f"\n[Pipeline] ✓ Complete in {elapsed_total:.1f}s")
        print(f"[Pipeline] Output saved → {output.resolve()}")

        # Final jersey number report
        summary = self.ocr_reader.summary()
        if summary["locked"]:
            print("\n  Jersey Numbers (Locked):")
            for tid, num in sorted(summary["locked"].items()):
                team_id   = self._team_ids.get(tid, -1)
                team_name = self.team_classifier.team_name(team_id) if self.team_classifier else "Unknown"
                print(f"    Player ID {tid:3d} → #{num}  ({team_name})")
        else:
            print("\n  No jersey numbers locked. Try a longer video or lower --confidence.")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Basketball AI — Step 4: Jersey Classifier & OCR",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--video",
        default=str(_HERE / "stephcurryvideo.mp4"),
        help="Path to input basketball video (default: stephcurryvideo.mp4)",
    )
    parser.add_argument(
        "--weights",
        default=str(_HERE / "checkpoint_best_ema.pth"),
        help="Path to RFDETR checkpoint (default: checkpoint_best_ema.pth)",
    )
    parser.add_argument(
        "--output",
        default="annotated_jersey_output.mp4",
        help="Path for annotated output video (default: annotated_jersey_output.mp4)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=300,
        help="Max frames to process. 0 = full video. (default: 300 = 10s @ 30fps)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.35,
        help="RFDETR detection confidence threshold (default: 0.35)",
    )
    parser.add_argument(
        "--ocr-interval",
        type=int,
        default=15,
        help="Run OCR every N frames per player (default: 15)",
    )
    parser.add_argument(
        "--vlm-model",
        default=None,
        help=(
            "Path to fine-tuned Qwen2-VL LoRA model directory. "
            "If omitted, EasyOCR is used (recommended for local execution)."
        ),
    )
    parser.add_argument(
        "--team-a",
        default="Team A",
        help="Display name for cluster 0 (default: 'Team A')",
    )
    parser.add_argument(
        "--team-b",
        default="Team B",
        help="Display name for cluster 1 (default: 'Team B')",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device for RFDETR inference (default: auto-detect)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        pipeline = JerseyClassifierPipeline(
            weights_path=args.weights,
            confidence_threshold=args.confidence,
            ocr_interval=args.ocr_interval,
            max_frames=args.max_frames,
            vlm_model_path=args.vlm_model,
            team_names={0: args.team_a, 1: args.team_b},
            device=args.device,
        )

        pipeline.run(
            source_video_path=args.video,
            output_video_path=args.output,
        )

    except KeyboardInterrupt:
        print("\n[Pipeline] Interrupted by user.", flush=True)
    except Exception as e:
        import traceback
        print("\n" + "=" * 60, flush=True)
        print("  PIPELINE ERROR", flush=True)
        print("=" * 60, flush=True)
        traceback.print_exc()
        print("\nTip: If you see a CUDA / memory error, try adding --device cpu", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
