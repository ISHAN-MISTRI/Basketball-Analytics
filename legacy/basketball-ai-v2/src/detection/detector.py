# -*- coding: utf-8 -*-
"""
src/detection/detector.py
=========================
BasketballDetector — wraps the fine-tuned RF-DETR model (checkpoint_best_ema.pth)
and exposes a clean predict() interface returning supervision Detections.

Trained Class Mapping (from Roboflow dataset in checkpoint_best_ema.pth):
  0: ball
  1: ball-in-basket
  2: number
  3: player
  4: player-in-possession
  5: player-jump-shot
  6: player-layup-dunk
  7: player-shot-block
  8: referee
  9: rim
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

# Block TensorFlow to prevent NumPy 2.x C-API crashes on Windows
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
sys.modules["tensorflow"] = None

import cv2
import numpy as np
import torch
import supervision as sv

# ---------------------------------------------------------------------------
# Class constants
# ---------------------------------------------------------------------------
CLASS_NAMES = {
    0: "ball",
    1: "ball-in-basket",
    2: "number",
    3: "player",
    4: "player-in-possession",
    5: "player-jump-shot",
    6: "player-layup-dunk",
    7: "player-shot-block",
    8: "referee",
    9: "rim",
}

CLASS_COLORS = {
    0: (0, 140, 255),    # ball                 → bright orange
    1: (0, 255, 255),    # ball-in-basket       → cyan
    2: (255, 0, 255),    # number               → magenta
    3: (0, 220, 100),    # player               → emerald green
    4: (0, 215, 255),    # player-in-possession → glowing gold/amber
    5: (255, 120, 0),    # player-jump-shot     → vivid orange
    6: (255, 50, 150),   # player-layup-dunk    → hot pink
    7: (130, 80, 255),   # player-shot-block    → purple
    8: (200, 200, 200),  # referee              → neutral referee grey/white
    9: (0, 0, 255),      # rim                  → red
}

NUM_CLASSES = 10

BALL_CLASS_IDS         = [0, 1]
JERSEY_CLASS_IDS       = [2]
PLAYER_CLASS_IDS       = [3, 4, 5, 6, 7]
BALL_HANDLER_CLASS_IDS = [4]
ACTION_CLASS_IDS       = [4, 5, 6, 7]
REFEREE_CLASS_IDS      = [8]
RIM_CLASS_IDS          = [9]


# ---------------------------------------------------------------------------
# Dynamic DinoV2 Patch for RF-DETR
# ---------------------------------------------------------------------------

def _patch_rfdetr_dinov2():
    """Patch rfdetr's DinoV2 backbone for patch_size=16 and num_windows=2."""
    try:
        from transformers import AutoConfig
        from rfdetr.models.backbone.dinov2_with_windowed_attn import (
            WindowedDinov2WithRegistersBackbone,
            WindowedDinov2WithRegistersConfig,
        )
        import rfdetr.models.backbone.dinov2 as d2

        if getattr(d2, "_is_patched_for_basketball", False):
            return

        def patched_init(
            self,
            shape=(640, 640),
            out_feature_indexes=[2, 4, 5, 9],
            size="base",
            use_registers=True,
            use_windowed_attn=True,
            gradient_checkpointing=False,
            patch_size=16,
            num_windows=2,
            **kwargs,
        ):
            super(d2.DinoV2, self).__init__()
            self.patch_size = patch_size
            name = (
                f"facebook/dinov2-with-registers-{size}"
                if use_registers
                else f"facebook/dinov2-{size}"
            )
            self.shape = shape
            window_block_indexes = set(range(out_feature_indexes[-1] + 1))
            window_block_indexes.difference_update(out_feature_indexes)
            window_block_indexes = list(window_block_indexes)

            dino_config = AutoConfig.from_pretrained(
                name,
                out_features=[f"stage{i}" for i in out_feature_indexes],
                return_dict=False,
            )
            dino_config.patch_size = patch_size

            windowed_dino_config = WindowedDinov2WithRegistersConfig(
                **dino_config.to_dict(),
                num_windows=num_windows,
                window_block_indexes=window_block_indexes,
                num_register_tokens=0 if not use_registers else 4,
                gradient_checkpointing=gradient_checkpointing,
            )
            self.encoder = WindowedDinov2WithRegistersBackbone(
                config=windowed_dino_config
            )
            self._out_feature_channels = [d2.size_to_width[size]] * len(
                out_feature_indexes
            )
            self._export = False

        def patched_forward(self, x):
            p = getattr(self, "patch_size", 16)
            assert (
                x.shape[2] % p == 0 and x.shape[3] % p == 0
            ), f"Dinov2 requires input shape to be divisible by {p}, got {x.shape}"
            x = self.encoder(x)
            return list(x[0])

        d2.DinoV2.__init__ = patched_init
        d2.DinoV2.forward = patched_forward
        d2._is_patched_for_basketball = True
    except Exception as e:
        warnings.warn(f"Failed to patch DinoV2: {e}", RuntimeWarning)


# ---------------------------------------------------------------------------
# BasketballDetector
# ---------------------------------------------------------------------------

class BasketballDetector:
    """
    Wraps the RF-DETR model trained on the basketball dataset.
    """

    def __init__(
        self,
        weights_path: str | Path,
        confidence_threshold: float = 0.35,
        device: str = "auto",
        num_classes: int = NUM_CLASSES,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.confidence_threshold = confidence_threshold
        self.num_classes = num_classes
        self._model = None
        self._backend = None

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.class_names = CLASS_NAMES
        self._load_model()

    def _load_model(self) -> None:
        """Load RF-DETR with DinoV2 patch; fall back to YOLOv8 if unavailable."""
        if not self.weights_path.exists():
            warnings.warn(
                f"Checkpoint {self.weights_path} not found. Falling back to YOLOv8n.",
                RuntimeWarning,
            )
            self._load_yolo_fallback()
            return

        try:
            _patch_rfdetr_dinov2()
            from rfdetr.detr import RFDETR

            print(f"[Detector] Loading RF-DETR checkpoint from {self.weights_path} on {self.device}...")
            ckpt = torch.load(
                self.weights_path, map_location="cpu", weights_only=False
            )
            cfg = dict(ckpt.get("model_config", {}))
            cfg["pretrain_weights"] = str(self.weights_path)
            cfg["device"] = self.device

            self._model = RFDETR(**cfg)
            self._backend = "rfdetr"
            print(f"[Detector] RF-DETR model successfully loaded on {self.device}!")
        except Exception as e:
            warnings.warn(
                f"Could not load RF-DETR checkpoint directly ({e}). Falling back to YOLOv8.",
                RuntimeWarning,
            )
            self._load_yolo_fallback()

    def _load_yolo_fallback(self) -> None:
        """Fallback: YOLOv8n pretrained on COCO."""
        from ultralytics import YOLO
        print("[Detector] Loading YOLOv8n fallback...")
        self._model = YOLO("yolov8n.pt")
        self._backend = "yolo_fallback"

    def predict(self, frame: np.ndarray) -> sv.Detections:
        """
        Run inference on a single BGR frame (OpenCV format).
        Returns sv.Detections with standardized fields: xyxy, confidence, class_id.
        """
        if self._backend == "rfdetr":
            return self._predict_rfdetr(frame)
        else:
            return self._predict_yolo_fallback(frame)

    def _predict_rfdetr(self, frame: np.ndarray) -> sv.Detections:
        from PIL import Image

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        try:
            detections = self._model.predict(
                pil_img,
                threshold=self.confidence_threshold,
            )
            return detections
        except Exception as e:
            warnings.warn(f"[Detector] Prediction failed: {e}", RuntimeWarning)
            return sv.Detections.empty()

    def _predict_yolo_fallback(self, frame: np.ndarray) -> sv.Detections:
        results = self._model(frame, verbose=False)[0]
        if results.boxes is None or len(results.boxes) == 0:
            return sv.Detections.empty()

        xyxy = results.boxes.xyxy.cpu().numpy()
        conf = results.boxes.conf.cpu().numpy()
        cls_ids = results.boxes.cls.cpu().numpy().astype(int)

        # Map COCO person (0) to basketball player (3), sports ball (32) to ball (0)
        valid_indices = []
        new_classes = []
        for i, c in enumerate(cls_ids):
            if c == 0:  # person -> player
                valid_indices.append(i)
                new_classes.append(3)
            elif c == 32:  # sports ball -> ball
                valid_indices.append(i)
                new_classes.append(0)

        if not valid_indices:
            return sv.Detections.empty()

        xyxy_sub = xyxy[valid_indices]
        conf_sub = conf[valid_indices]
        class_id_sub = np.array(new_classes, dtype=int)

        return sv.Detections(
            xyxy=xyxy_sub,
            confidence=conf_sub,
            class_id=class_id_sub,
        )

    # ------------------------------------------------------------------
    # Category filter methods
    # ------------------------------------------------------------------

    @staticmethod
    def _filter_by_class(
        detections: sv.Detections, class_ids: List[int]
    ) -> sv.Detections:
        if detections.class_id is None or len(detections) == 0:
            return sv.Detections.empty()
        mask = np.isin(detections.class_id, class_ids)
        if not np.any(mask):
            return sv.Detections.empty()
        return detections[mask]

    def predict_players(self, frame: np.ndarray) -> sv.Detections:
        """Return player detections (class 3-7)."""
        dets = self.predict(frame)
        return self._filter_by_class(dets, PLAYER_CLASS_IDS)

    def predict_referees(self, frame: np.ndarray) -> sv.Detections:
        """Return referee detections (class 8)."""
        dets = self.predict(frame)
        return self._filter_by_class(dets, REFEREE_CLASS_IDS)

    def predict_ball(self, frame: np.ndarray) -> sv.Detections:
        """Return basketball detections (class 0, 1)."""
        dets = self.predict(frame)
        return self._filter_by_class(dets, BALL_CLASS_IDS)

    def predict_ball_handlers(self, frame: np.ndarray) -> sv.Detections:
        """Return player-in-possession detections (class 4)."""
        dets = self.predict(frame)
        return self._filter_by_class(dets, BALL_HANDLER_CLASS_IDS)

    def predict_jersey_numbers(self, frame: np.ndarray) -> sv.Detections:
        """Return jersey number detections (class 2)."""
        dets = self.predict(frame)
        return self._filter_by_class(dets, JERSEY_CLASS_IDS)

    def predict_all_entities(
        self, frame: np.ndarray
    ) -> Dict[str, sv.Detections]:
        """
        Run single forward pass and categorize into separated entities.
        Returns:
            {
                "players": sv.Detections,
                "referees": sv.Detections,
                "ball": sv.Detections,
                "jersey_numbers": sv.Detections,
                "rims": sv.Detections,
                "all": sv.Detections,
            }
        """
        all_dets = self.predict(frame)
        return {
            "players": self._filter_by_class(all_dets, PLAYER_CLASS_IDS),
            "referees": self._filter_by_class(all_dets, REFEREE_CLASS_IDS),
            "ball": self._filter_by_class(all_dets, BALL_CLASS_IDS),
            "jersey_numbers": self._filter_by_class(all_dets, JERSEY_CLASS_IDS),
            "rims": self._filter_by_class(all_dets, RIM_CLASS_IDS),
            "all": all_dets,
        }

    def class_name(self, class_id: int) -> str:
        return CLASS_NAMES.get(int(class_id), f"class_{class_id}")

    @property
    def backend(self) -> str:
        return self._backend or "unloaded"


# ---------------------------------------------------------------------------
# IoS (Intersection over Smaller Area) helper for Jersey Linking
# ---------------------------------------------------------------------------

def compute_ios(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute Intersection over Smaller Area (IoS) between two bounding boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    intersection = inter_w * inter_h

    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    smaller = min(area_a, area_b)

    if smaller <= 0:
        return 0.0
    return float(intersection / smaller)


def match_jerseys_to_players(
    jersey_detections: sv.Detections,
    player_detections: sv.Detections,
    ios_threshold: float = 0.5,
) -> dict:
    """
    Match jersey number bounding boxes to the player box that contains them.
    Returns: {player_tracker_id: jersey_bbox_xyxy}
    """
    if (
        len(jersey_detections) == 0
        or len(player_detections) == 0
        or player_detections.tracker_id is None
    ):
        return {}

    matches: dict = {}
    for j_idx in range(len(jersey_detections)):
        j_box = jersey_detections.xyxy[j_idx]
        best_ios = ios_threshold
        best_player_id = None

        for p_idx in range(len(player_detections)):
            p_box = player_detections.xyxy[p_idx]
            ios = compute_ios(j_box, p_box)
            if ios >= best_ios:
                best_ios = ios
                best_player_id = player_detections.tracker_id[p_idx]

        if best_player_id is not None:
            matches[int(best_player_id)] = j_box

    return matches
