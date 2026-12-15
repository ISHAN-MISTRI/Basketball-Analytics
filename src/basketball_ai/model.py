"""Native RF-DETR checkpoint adapter, ported from the tested demo backend."""

import hashlib
from pathlib import Path

CLASSES = {
    0: "ball",
    1: "ball_in_basket",
    2: "jersey_number",
    3: "player",
    4: "player_ball_handler",
    5: "player_jump_shot",
    6: "player_layup_dunk",
    7: "player_shot_block",
    8: "referee",
    9: "rim",
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class Detector:
    def __init__(self, weights, threshold=0.3, device="cuda"):
        from rfdetr import RFDETRSmall

        self.threshold = threshold
        self.model = RFDETRSmall(
            pretrain_weights=str(weights), num_classes=10, device=device
        )

    def predict(self, image):
        from PIL import Image

        detections = self.model.predict(
            Image.fromarray(image[:, :, ::-1]), threshold=self.threshold
        )
        return [
            {
                "box": [round(float(v), 2) for v in box],
                "confidence": round(float(conf), 5),
                "class_id": int(cls),
                "class_name": CLASSES.get(int(cls), "unmapped"),
            }
            for box, conf, cls in zip(
                detections.xyxy, detections.confidence, detections.class_id
            )
        ]
