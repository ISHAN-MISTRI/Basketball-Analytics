# -*- coding: utf-8 -*-
"""
src/ocr/jersey_reader.py

JerseyOCRReader — reads jersey numbers from cropped player images.

Strategy
--------
1. Pre-process the crop: upscale, CLAHE contrast enhancement, denoise.
2. Run EasyOCR (digit-only mode) to get candidate text.
3. Keep only digit characters; discard empty results.
4. Apply per-tracker consensus voting:
   - Store up to HISTORY_WINDOW predictions per player.
   - Return the most-frequent prediction.
   - Once a number is seen LOCK_THRESHOLD times consecutively, lock it
     permanently (no more OCR calls for that player).

Swap-in point for VLM
---------------------
If you export the fine-tuned Qwen2-VL LoRA from Colab and save it locally,
replace `JerseyOCRReader` with `VLMJerseyReader` — it has the same interface.
"""

from __future__ import annotations

import re
from collections import deque, Counter
from pathlib import Path
from typing import Dict, Optional, Deque

import cv2
import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Image pre-processing helpers
# ---------------------------------------------------------------------------

def _preprocess_jersey_crop(
    bgr_crop: np.ndarray,
    target_height: int = 128,
) -> np.ndarray:
    """
    Upscale, enhance contrast, and convert to grayscale for best OCR results.

    Parameters
    ----------
    bgr_crop : np.ndarray
        Raw BGR crop from the video frame.
    target_height : int
        Minimum height to upscale to (preserves aspect ratio).

    Returns
    -------
    np.ndarray
        Pre-processed BGR image ready for OCR.
    """
    h, w = bgr_crop.shape[:2]
    if h == 0 or w == 0:
        return bgr_crop

    # 1. Upscale small crops (jersey numbers are often tiny)
    if h < target_height:
        scale = target_height / h
        new_w = max(1, int(w * scale))
        bgr_crop = cv2.resize(bgr_crop, (new_w, target_height), interpolation=cv2.INTER_CUBIC)

    # 2. Convert to LAB and apply CLAHE on the L channel
    lab = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    l_ch = clahe.apply(l_ch)
    enhanced_lab = cv2.merge([l_ch, a_ch, b_ch])
    enhanced_bgr = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

    # 3. Slight Gaussian denoise
    enhanced_bgr = cv2.GaussianBlur(enhanced_bgr, (3, 3), 0)

    return enhanced_bgr


def _extract_digits(raw_text: str) -> str:
    """Return only the digit characters from an OCR result string."""
    digits = re.sub(r"\D", "", raw_text)
    # Jersey numbers are 1-99 (1-2 digits)
    if len(digits) > 2:
        digits = digits[:2]
    return digits


# ---------------------------------------------------------------------------
# EasyOCR-based reader (primary)
# ---------------------------------------------------------------------------

class JerseyOCRReader:
    """
    Primary jersey-number reader using EasyOCR.

    Parameters
    ----------
    history_window : int
        Number of past predictions stored per tracker ID.
    lock_threshold : int
        Minimum count of the same prediction before it is locked permanently.
    confidence_min : float
        Minimum EasyOCR confidence score to accept a reading.
    """

    def __init__(
        self,
        history_window: int = 10,
        lock_threshold: int = 3,
        confidence_min: float = 0.4,
        gpu: bool = True,
    ) -> None:
        self.history_window = history_window
        self.lock_threshold = lock_threshold
        self.confidence_min = confidence_min

        self._reader = None
        self._history: Dict[int, Deque[str]] = {}
        self._locked: Dict[int, str] = {}   # permanently settled numbers

        self._init_reader(gpu)

    def _init_reader(self, gpu: bool) -> None:
        try:
            import easyocr  # type: ignore
            # digits only — allowlist filters out letters
            self._reader = easyocr.Reader(
                ["en"],
                gpu=gpu,
                verbose=False,
            )
            print("[JerseyOCR] EasyOCR reader initialised.")
        except ImportError:
            raise ImportError(
                "EasyOCR not installed. Run: pip install easyocr"
            )

    # ------------------------------------------------------------------
    # Main interface
    # ------------------------------------------------------------------

    def is_locked(self, tracker_id: int) -> bool:
        """Return True if this player's jersey number has been permanently settled."""
        return int(tracker_id) in self._locked

    def get_locked(self, tracker_id: int) -> Optional[str]:
        """Return the locked jersey number for a tracker ID (or None)."""
        return self._locked.get(int(tracker_id))

    def read(
        self,
        bgr_crop: np.ndarray,
        tracker_id: int,
        jersey_crop: Optional[np.ndarray] = None,
    ) -> str:
        """
        Read jersey number from a player crop.

        Parameters
        ----------
        bgr_crop : np.ndarray
            Full player bounding box crop (BGR).
        tracker_id : int
            Stable tracker ID for this player (used for consensus history).
        jersey_crop : np.ndarray, optional
            If provided, this tighter jersey-number crop (from RFDETR class 4)
            is used for OCR instead of the full player crop.  Preferred.

        Returns
        -------
        str
            The consensus jersey number string, or "" if not yet confident.
        """
        tid = int(tracker_id)

        # Fast path: already locked
        if tid in self._locked:
            return self._locked[tid]

        # Choose which crop to OCR
        crop_to_use = jersey_crop if jersey_crop is not None else bgr_crop
        if crop_to_use is None or crop_to_use.size == 0:
            return ""

        # Pre-process
        processed = _preprocess_jersey_crop(crop_to_use)

        # Run OCR
        raw_prediction = self._run_easyocr(processed)
        digit_prediction = _extract_digits(raw_prediction)

        # Update history
        if tid not in self._history:
            self._history[tid] = deque(maxlen=self.history_window)

        if digit_prediction:
            self._history[tid].append(digit_prediction)

        # Compute consensus
        consensus = self._get_consensus(tid)

        # Lock if threshold reached
        if consensus and self._history[tid].count(consensus) >= self.lock_threshold:
            self._locked[tid] = consensus
            print(f"[JerseyOCR] Locked player {tid} → #{consensus}")

        return consensus

    def reset_player(self, tracker_id: int) -> None:
        """Clear history for a tracker ID (call when a track is lost)."""
        tid = int(tracker_id)
        self._history.pop(tid, None)
        # Do NOT clear _locked — keep the settled number even if re-detected

    def reset_all(self) -> None:
        """Clear all histories (but keep locks)."""
        self._history.clear()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _run_easyocr(self, bgr: np.ndarray) -> str:
        """Run EasyOCR on a BGR image, return the highest-confidence digit string."""
        if self._reader is None:
            return ""

        try:
            # EasyOCR expects BGR or RGB; it handles both
            results = self._reader.readtext(
                bgr,
                allowlist="0123456789",
                detail=1,
                paragraph=False,
            )
        except Exception:
            return ""

        if not results:
            return ""

        # results: [(bbox, text, confidence), ...]
        # Pick highest-confidence result
        best_text = ""
        best_conf = self.confidence_min - 0.001  # must beat threshold

        for _, text, conf in results:
            if conf > best_conf and text.strip():
                best_conf = conf
                best_text = text.strip()

        return best_text

    def _get_consensus(self, tracker_id: int) -> str:
        """Return the most-common prediction from the history window."""
        history = self._history.get(tracker_id)
        if not history:
            return ""
        counter = Counter(history)
        most_common, _ = counter.most_common(1)[0]
        return most_common

    def summary(self) -> dict:
        """Return current state of all tracked players."""
        return {
            "locked": dict(self._locked),
            "history_counts": {
                tid: len(hist) for tid, hist in self._history.items()
            },
        }


# ---------------------------------------------------------------------------
# VLM-based reader — plug-in replacement (requires fine-tuned LoRA model)
# ---------------------------------------------------------------------------

class VLMJerseyReader:
    """
    Drop-in replacement for JerseyOCRReader that uses the fine-tuned
    Qwen2-VL-2B LoRA model exported from Colab.

    Usage
    -----
    Export the model from Colab:
        model.save_pretrained("lora_model_basketball_ocr")
        tokenizer.save_pretrained("lora_model_basketball_ocr")
    Then download to: basketball_analytics/models/lora_model_basketball_ocr/

    Then swap in:
        reader = VLMJerseyReader("models/lora_model_basketball_ocr")
    """

    OCR_PROMPT = (
        "What is the jersey number visible in this image? "
        "Answer only with the exact number."
    )

    def __init__(
        self,
        model_path: str | Path,
        history_window: int = 10,
        lock_threshold: int = 3,
        load_in_4bit: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.history_window = history_window
        self.lock_threshold = lock_threshold
        self.load_in_4bit = load_in_4bit

        self._model = None
        self._tokenizer = None
        self._history: Dict[int, Deque[str]] = {}
        self._locked: Dict[int, str] = {}

        self._load_vlm()

    def _load_vlm(self) -> None:
        # Auto-extract from zip if the folder doesn't exist yet
        if not self.model_path.exists():
            self._try_auto_extract()

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"LoRA model folder not found: {self.model_path}\n"
                "Please extract lora_model_basketball_ocr.zip to:\n"
                f"  {self.model_path}\n"
                "Run this in PowerShell from the basketball_analytics folder:\n"
                "  Expand-Archive lora_model_basketball_ocr.zip -DestinationPath models\\"
            )

        print(f"[VLMJerseyReader] Loading fine-tuned VLM from {self.model_path} ...", flush=True)

        # Try loading with standard Hugging Face transformers + PEFT first,
        # which is robust on Windows and consumer GPUs.
        try:
            print("[VLMJerseyReader] Attempting load using standard transformers + PEFT...", flush=True)
            import torch
            from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
            from peft import PeftModel

            model_id = "Qwen/Qwen2-VL-2B-Instruct"

            # Attempt 4-bit loading via bitsandbytes if available
            try:
                from transformers import BitsAndBytesConfig
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
                print("[VLMJerseyReader] Loading base model in 4-bit...", flush=True)
                base_model = Qwen2VLForConditionalGeneration.from_pretrained(
                    model_id,
                    quantization_config=quantization_config,
                    device_map="auto",
                )
            except Exception as e:
                print(f"[VLMJerseyReader] 4-bit loading failed ({e}). Loading in 16-bit float...", flush=True)
                base_model = Qwen2VLForConditionalGeneration.from_pretrained(
                    model_id,
                    torch_dtype=torch.float16,
                    device_map="auto",
                )

            print("[VLMJerseyReader] Merging LoRA adapter weights...", flush=True)
            self._model = PeftModel.from_pretrained(base_model, str(self.model_path))
            self._tokenizer = AutoProcessor.from_pretrained(model_id)
            self._is_unsloth = False
            print("[VLMJerseyReader] VLM loaded successfully via transformers + PEFT.", flush=True)

        except Exception as standard_err:
            print(f"[VLMJerseyReader] Standard transformers load failed: {standard_err}", flush=True)
            print("[VLMJerseyReader] Falling back to Unsloth...", flush=True)
            try:
                from unsloth import FastVisionModel  # type: ignore
                self._model, self._tokenizer = FastVisionModel.from_pretrained(
                    model_name=str(self.model_path),
                    load_in_4bit=self.load_in_4bit,
                )
                FastVisionModel.for_inference(self._model)
                self._is_unsloth = True
                print("[VLMJerseyReader] Model ready (loaded via Unsloth).", flush=True)
            except Exception as unsloth_err:
                raise RuntimeError(
                    f"Failed to load VLM. Standard loading error: {standard_err}. "
                    f"Unsloth loading error: {unsloth_err}."
                )

    def _try_auto_extract(self) -> None:
        """
        If a .zip with the same name as the model folder exists nearby,
        auto-extract it.  Handles both flat and nested zip structures.
        """
        import zipfile

        # Search for a matching zip in common locations
        model_name = self.model_path.name           # e.g. lora_model_basketball_ocr
        search_dirs = [
            self.model_path.parent,                 # models/
            self.model_path.parent.parent,          # basketball_analytics/
            self.model_path.parent.parent.parent,   # project root
        ]

        zip_path = None
        for d in search_dirs:
            candidate = d / f"{model_name}.zip"
            if candidate.exists():
                zip_path = candidate
                break

        if zip_path is None:
            return  # No zip found; FileNotFoundError will be raised by caller

        print(f"[VLMJerseyReader] Found zip at {zip_path}. Auto-extracting ...", flush=True)
        extract_to = self.model_path.parent
        extract_to.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(str(zip_path), "r") as zf:
            zf.extractall(str(extract_to))

        # Handle nested folder (zip extracts to models/lora.../lora.../)
        nested = extract_to / model_name / model_name
        if nested.exists() and not self.model_path.exists():
            import shutil
            shutil.move(str(nested), str(self.model_path))

        if self.model_path.exists():
            print(f"[VLMJerseyReader] Extracted to {self.model_path}", flush=True)
        else:
            print(
                f"[VLMJerseyReader] Warning: extraction done but "
                f"{self.model_path} not found. "
                "Check zip structure manually.",
                flush=True
            )

    # Shared interface (same as JerseyOCRReader)
    def is_locked(self, tracker_id: int) -> bool:
        return int(tracker_id) in self._locked

    def get_locked(self, tracker_id: int) -> Optional[str]:
        return self._locked.get(int(tracker_id))

    def read(
        self,
        bgr_crop: np.ndarray,
        tracker_id: int,
        jersey_crop: Optional[np.ndarray] = None,
    ) -> str:
        tid = int(tracker_id)
        if tid in self._locked:
            return self._locked[tid]

        crop_to_use = jersey_crop if jersey_crop is not None else bgr_crop
        if crop_to_use is None or crop_to_use.size == 0:
            return ""

        rgb_crop = cv2.cvtColor(
            _preprocess_jersey_crop(crop_to_use), cv2.COLOR_BGR2RGB
        )
        pil_img = Image.fromarray(rgb_crop)
        prediction = self._run_vlm(pil_img)
        digit_pred = _extract_digits(prediction)

        if tid not in self._history:
            self._history[tid] = deque(maxlen=self.history_window)
        if digit_pred:
            self._history[tid].append(digit_pred)

        consensus = self._get_consensus(tid)
        if consensus and list(self._history[tid]).count(consensus) >= self.lock_threshold:
            self._locked[tid] = consensus
            print(f"[VLMJerseyReader] Locked player {tid} → #{consensus}", flush=True)

        return consensus

    def reset_player(self, tracker_id: int) -> None:
        self._history.pop(int(tracker_id), None)

    def reset_all(self) -> None:
        self._history.clear()

    def _run_vlm(self, pil_img: Image.Image) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": self.OCR_PROMPT},
                ],
            }
        ]

        if not getattr(self, "_is_unsloth", False):
            # Standard transformers Qwen2-VL inference
            import torch
            processor = self._tokenizer

            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = processor(
                text=[text],
                images=[pil_img],
                padding=True,
                return_tensors="pt",
            ).to("cuda")

            with torch.no_grad():
                outputs = self._model.generate(
                    **inputs,
                    max_new_tokens=8,
                    use_cache=True,
                )

            # Decode output
            generated_ids = [
                output_ids[len(input_ids) :]
                for input_ids, output_ids in zip(inputs.input_ids, outputs)
            ]
            prediction = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()

            return prediction
        else:
            # Unsloth inference path
            input_text = self._tokenizer.apply_chat_template(
                messages, add_generation_prompt=True
            )
            inputs = self._tokenizer(
                pil_img,
                input_text,
                add_special_tokens=False,
                return_tensors="pt",
            ).to("cuda")

            with __import__("torch").no_grad():
                outputs = self._model.generate(
                    **inputs,
                    max_new_tokens=8,
                    use_cache=True,
                    pad_token_id=self._tokenizer.eos_token_id,
                )

            generated = outputs[0][inputs["input_ids"].shape[1]:]
            prediction = self._tokenizer.decode(generated, skip_special_tokens=True).strip()
            return prediction

    def _get_consensus(self, tracker_id: int) -> str:
        history = self._history.get(tracker_id)
        if not history:
            return ""
        counter = Counter(history)
        most_common, _ = counter.most_common(1)[0]
        return most_common

    def summary(self) -> dict:
        return {
            "locked": dict(self._locked),
            "history_counts": {
                tid: len(hist) for tid, hist in self._history.items()
            },
        }
