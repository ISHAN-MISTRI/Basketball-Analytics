# -*- coding: utf-8 -*-
"""
src/tracking/sam2_tracker.py

Two tracker implementations behind a common interface:

  ByteTrackWrapper  — wraps supervision's ByteTrack (default, no extra deps).
  SAM2Tracker       — uses SAM 2 for pixel-level segmentation + tracking
                      (requires sam2 library and model checkpoint).

Both expose:
    tracker.update(detections, frame) -> sv.Detections (with tracker_id)
"""

from __future__ import annotations

import warnings
from typing import Optional

import cv2
import numpy as np
import supervision as sv


# ---------------------------------------------------------------------------
# Shared mask-cleanup utility
# ---------------------------------------------------------------------------

def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """
    Given a binary mask (uint8, 0/255), remove all connected components
    except the largest one.  Fixes SAM 2's tendency to accidentally attach
    a passing ball or background blob to a player's mask.

    Parameters
    ----------
    mask : np.ndarray
        Binary mask (H, W), dtype uint8.

    Returns
    -------
    np.ndarray
        Cleaned binary mask (H, W), dtype uint8.
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    if num_labels <= 1:
        return mask  # nothing to clean

    # Component 0 is the background — skip it
    component_areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = int(np.argmax(component_areas)) + 1  # +1 for background offset

    clean = np.zeros_like(mask)
    clean[labels == largest_label] = 255
    return clean


# ---------------------------------------------------------------------------
# ByteTrackWrapper  (default)
# ---------------------------------------------------------------------------

class ByteTrackWrapper:
    """
    Thin wrapper around supervision's ByteTrack.

    Provides the same interface as SAM2Tracker so they are interchangeable.
    """

    def __init__(
        self,
        frame_rate: int = 30,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 30,
        minimum_matching_threshold: float = 0.8,
        minimum_consecutive_frames: int = 1,
    ) -> None:
        # supervision ≥0.21 ByteTrack signature
        try:
            self._tracker = sv.ByteTrack(
                frame_rate=frame_rate,
                track_activation_threshold=track_activation_threshold,
                lost_track_buffer=lost_track_buffer,
                minimum_matching_threshold=minimum_matching_threshold,
                minimum_consecutive_frames=minimum_consecutive_frames,
            )
        except TypeError:
            # Older supervision versions use different param names
            self._tracker = sv.ByteTrack()

        print("[Tracker] ByteTrack initialised.")

    def update(
        self,
        detections: sv.Detections,
        frame: Optional[np.ndarray] = None,  # unused, present for interface parity
    ) -> sv.Detections:
        """
        Update tracker with new detections.

        Parameters
        ----------
        detections : sv.Detections
            Raw detections from the detector for this frame.
        frame : np.ndarray, optional
            Current video frame (not used by ByteTrack, accepted for API compat).

        Returns
        -------
        sv.Detections
            Same detections augmented with .tracker_id.
        """
        if len(detections) == 0:
            return detections

        return self._tracker.update_with_detections(detections)

    def reset(self) -> None:
        """Reset tracker state (call between videos)."""
        try:
            self._tracker.reset()
        except AttributeError:
            # Re-init if reset() not available
            self._tracker = sv.ByteTrack()


# ---------------------------------------------------------------------------
# SAM2Tracker  (optional, pixel-level)
# ---------------------------------------------------------------------------

class SAM2Tracker:
    """
    Wraps SAM 2 (Segment Anything Model 2) for pixel-level player tracking.

    SAM 2 is prompted with bounding boxes from RFDETR each frame; it
    generates segmentation masks and tracks them via visual embeddings.

    Requires
    --------
    pip install sam2
    Checkpoint: sam2.1_hiera_large.pt  (download from Meta AI)

    Parameters
    ----------
    checkpoint_path : str
        Path to the SAM 2 model weights (.pt file).
    config_file : str
        SAM 2 config name, e.g. "sam2.1_hiera_l.yaml".
    device : str
        "cuda" or "cpu".
    min_mask_area : int
        Discard mask components smaller than this area (pixels²).
    """

    def __init__(
        self,
        checkpoint_path: str = "sam2.1_hiera_large.pt",
        config_file: str = "sam2.1_hiera_l.yaml",
        device: str = "cuda",
        min_mask_area: int = 500,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.config_file = config_file
        self.device = device
        self.min_mask_area = min_mask_area

        self._predictor = None
        self._track_ids: dict = {}   # internal object_id → tracker_id
        self._next_id: int = 1
        self._frame_idx: int = 0
        self._inference_state = None

        self._load_sam2()

    def _load_sam2(self) -> None:
        """Load SAM 2 predictor (video predictor for tracking)."""
        try:
            from sam2.build_sam import build_sam2_video_predictor  # type: ignore
        except ImportError:
            raise ImportError(
                "SAM 2 not installed.\n"
                "Run: pip install 'git+https://github.com/facebookresearch/sam2.git'\n"
                "Then download: sam2.1_hiera_large.pt from Meta AI.\n"
                "Alternatively use ByteTrackWrapper which has no extra dependencies."
            )

        print(f"[Tracker] Loading SAM 2 from {self.checkpoint_path} ...")
        self._predictor = build_sam2_video_predictor(
            self.config_file,
            self.checkpoint_path,
            device=self.device,
        )
        print("[Tracker] SAM 2 loaded.")

    def init_state(self, video_path: str) -> None:
        """
        Initialise SAM 2 video state for a new video.
        Must be called once before the frame loop.
        """
        if self._predictor is None:
            return
        self._inference_state = self._predictor.init_state(video_path=video_path)
        self._frame_idx = 0
        self._track_ids = {}
        self._next_id = 1

    def update(
        self,
        detections: sv.Detections,
        frame: np.ndarray,
    ) -> sv.Detections:
        """
        Update SAM 2 with bounding boxes, get back masks + tracking IDs.

        Returns
        -------
        sv.Detections
            Detections augmented with .tracker_id and .mask (H×W bool arrays).
        """
        if self._predictor is None or self._inference_state is None:
            warnings.warn(
                "[SAM2Tracker] Predictor not initialised. Call init_state() first.",
                RuntimeWarning,
            )
            return detections

        if len(detections) == 0:
            self._frame_idx += 1
            return detections

        # Add each detected bounding box as a SAM 2 prompt
        obj_ids_this_frame = []
        for bbox in detections.xyxy:
            obj_id = self._next_id
            self._next_id += 1
            x1, y1, x2, y2 = bbox
            self._predictor.add_new_points_or_box(
                inference_state=self._inference_state,
                frame_idx=self._frame_idx,
                obj_id=obj_id,
                box=np.array([x1, y1, x2, y2], dtype=np.float32),
            )
            obj_ids_this_frame.append(obj_id)

        # Propagate and get masks for this frame
        masks_out: list = []
        tracker_ids_out: list = []

        for out_frame_idx, out_obj_ids, out_mask_logits in (
            self._predictor.propagate_in_video(self._inference_state)
        ):
            if out_frame_idx != self._frame_idx:
                continue  # only process current frame

            for i, obj_id in enumerate(out_obj_ids):
                mask = (out_mask_logits[i] > 0.0).cpu().numpy().squeeze()
                mask_uint8 = (mask.astype(np.uint8)) * 255
                # Cleanup: keep only the largest connected component
                mask_uint8 = keep_largest_component(mask_uint8)
                # Discard tiny blobs
                if mask_uint8.sum() // 255 < self.min_mask_area:
                    continue
                masks_out.append(mask.astype(bool))
                tracker_ids_out.append(obj_id)
            break  # done with current frame

        self._frame_idx += 1

        if not tracker_ids_out:
            return detections

        # Build new detections from masks
        import torch  # type: ignore
        from supervision.detection.utils import mask_to_xyxy  # type: ignore

        new_xyxy = mask_to_xyxy(np.stack(masks_out))
        new_dets = sv.Detections(
            xyxy=new_xyxy,
            mask=np.stack(masks_out),
            tracker_id=np.array(tracker_ids_out),
            # Carry over class_id and confidence from original detections if sizes match
            class_id=(
                detections.class_id[: len(tracker_ids_out)]
                if detections.class_id is not None
                else None
            ),
            confidence=(
                detections.confidence[: len(tracker_ids_out)]
                if detections.confidence is not None
                else None
            ),
        )
        return new_dets

    def reset(self) -> None:
        """Reset tracker state (call between videos)."""
        self._track_ids = {}
        self._next_id = 1
        self._frame_idx = 0
        self._inference_state = None


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------

def build_tracker(
    tracker_type: str = "bytetrack",
    **kwargs,
) -> ByteTrackWrapper | SAM2Tracker:
    """
    Construct and return the requested tracker.

    Parameters
    ----------
    tracker_type : str
        "bytetrack" (default) or "sam2".
    **kwargs
        Passed directly to the tracker constructor.

    Returns
    -------
    ByteTrackWrapper or SAM2Tracker
    """
    tracker_type = tracker_type.lower().replace("-", "").replace("_", "")
    if tracker_type in ("bytetrack", "byte"):
        return ByteTrackWrapper(**kwargs)
    elif tracker_type in ("sam2", "sam"):
        return SAM2Tracker(**kwargs)
    else:
        raise ValueError(
            f"Unknown tracker type: {tracker_type!r}. "
            "Choose 'bytetrack' or 'sam2'."
        )
