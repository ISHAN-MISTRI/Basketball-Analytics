"""Load the native RF-DETR version recorded in the supplied trained weights."""
from pathlib import Path
import numpy as np
from PIL import Image
import supervision as sv


class BasketballDetector:
    def __init__(self, weights_path: Path, confidence_threshold=.40, device='cuda'):
        from rfdetr import RFDETRSmall
        self.threshold = confidence_threshold
        self.model = RFDETRSmall(pretrain_weights=str(weights_path), num_classes=10, device=device)
        self._backend = 'rfdetr'

    def predict_all_entities(self, bgr):
        detections = self.model.predict(Image.fromarray(bgr[:,:,::-1]), threshold=self.threshold)
        def subset(classes):
            if detections.class_id is None:
                return sv.Detections.empty()
            return detections[np.isin(detections.class_id, classes)]
        return {'players':subset([3,4,5,6,7]),'ball':subset([0,1]),'jersey_numbers':subset([2]),'referees':subset([8]),'rim':subset([9])}


def match_jerseys_to_players(numbers, players):
    matches = {}
    if players.tracker_id is None:
        return matches
    for number in numbers.xyxy:
        center = (number[:2] + number[2:]) / 2
        candidates = []
        for i, box in enumerate(players.xyxy):
            if box[0] <= center[0] <= box[2] and box[1] <= center[1] <= box[3]:
                torso_center = np.array([(box[0]+box[2])/2, box[1]+.35*(box[3]-box[1])])
                candidates.append((float(np.linalg.norm(center-torso_center)),int(players.tracker_id[i])))
        if candidates:
            matches[min(candidates)[1]] = number
    return matches
