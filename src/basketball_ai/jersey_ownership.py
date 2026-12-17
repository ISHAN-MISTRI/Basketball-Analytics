"""Analysis-only number ownership using observed pose torsos before loose boxes."""

import cv2
import numpy as np


def clear_torso_separation(first, second):
    polygons = []
    for person in [first, second]:
        kp = np.array(person.get("keypoints", []))
        height = person["box"][3] - person["box"][1]
        if kp.shape != (17, 3) or min(kp[j, 2] for j in [5, 6, 11, 12]) < 0.5:
            return False
        poly = cv2.convexHull(kp[[5, 6, 12, 11], :2].astype(np.float32))
        if cv2.contourArea(poly) < height * height * 0.015:
            return False
        polygons.append(poly)
    intersection, _ = cv2.intersectConvexConvex(*polygons)
    union = sum(cv2.contourArea(p) for p in polygons) - intersection
    return union > 0 and intersection / union < 0.25


def number_owner(frame, number_box):
    if frame["mode"] != "wide":
        return None
    center = ((number_box[0] + number_box[2]) / 2, (number_box[1] + number_box[3]) / 2)
    pose_owners = []
    unposed_owners = []
    for person in frame["players"]:
        if person["source"] != "detected":
            continue
        box = person["box"]
        height = box[3] - box[1]
        kp = np.array(person.get("keypoints", []))
        if kp.shape == (17, 3) and min(kp[j, 2] for j in [5, 6, 11, 12]) >= 0.4:
            poly = kp[[5, 6, 12, 11], :2].astype(np.float32)
            if abs(cv2.contourArea(poly)) < height * height * 0.015:
                continue
            if cv2.pointPolygonTest(poly, center, False) >= 0:
                pose_owners.append(person)
        elif (
            box[0] < center[0] < box[2]
            and box[1] + height * 0.18 < center[1] < box[1] + height * 0.62
        ):
            unposed_owners.append(person)
    if len(pose_owners) == 1 and not unposed_owners:
        return pose_owners[0]
    if pose_owners:
        return None
    return unposed_owners[0] if len(unposed_owners) == 1 else None
