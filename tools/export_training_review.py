"""Create unapproved annotation seeds; predictions are never ground truth."""

import argparse, hashlib, json
from pathlib import Path
import cv2
from basketball_ai.model import CLASSES


def main():
    p = argparse.ArgumentParser()
    for k in ["video", "detections", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--samples", type=int, default=96)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "images").mkdir()
    rows = [json.loads(l) for l in a.detections.open()]
    indices = sorted(
        {round(i * (len(rows) - 1) / (a.samples - 1)) for i in range(a.samples)}
    )
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(5)
    images = []
    annotations = []
    tasks = []
    for j, i in enumerate(indices):
        row = rows[i]
        n = round(row["video_time_s"] * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, n)
        ok, im = cap.read()
        if not ok:
            raise RuntimeError(n)
        name = f"frame_{n:06d}.jpg"
        path = a.output / "images" / name
        cv2.imwrite(str(path), im)
        images.append(
            {
                "id": j,
                "file_name": "images/" + name,
                "width": im.shape[1],
                "height": im.shape[0],
            }
        )
        for e in row["entities"]:
            if e["confidence"] < 0.5:
                continue
            x, y, x2, y2 = e["box"]
            x = max(0, x)
            y = max(0, y)
            x2 = min(im.shape[1], x2)
            y2 = min(im.shape[0], y2)
            if x2 <= x or y2 <= y:
                continue
            annotations.append(
                {
                    "id": len(annotations),
                    "image_id": j,
                    "category_id": e["class_id"],
                    "bbox": [x, y, x2 - x, y2 - y],
                    "area": (x2 - x) * (y2 - y),
                    "iscrowd": 0,
                    "seed_confidence": e["confidence"],
                }
            )
        tasks.append(
            {
                "image_id": j,
                "image": "images/" + name,
                "video_time_s": row["video_time_s"],
                "source_frame": n,
                "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "reviewed": False,
                "split": "unassigned",
                "group_id": None,
                "reviewer": None,
            }
        )
        if j % 16 == 0:
            print(f"Annotation seeds {j}/{len(indices)}", flush=True)
    cap.release()
    (a.output / "model_proposals.coco.json").write_text(
        json.dumps(
            {
                "images": images,
                "annotations": annotations,
                "categories": [{"id": i, "name": name} for i, name in CLASSES.items()],
                "label_status": "Unreviewed model proposals, not training ground truth",
            },
            indent=2,
        )
    )
    (a.output / "annotation_tasks.json").write_text(
        json.dumps(
            {
                "source_video_sha256": hashlib.sha256(a.video.read_bytes()).hexdigest(),
                "images": tasks,
                "training_allowed": False,
                "instructions": "Correct all boxes/classes and jersey identity labels. Assign disjoint possession/game groups to train/valid/test; current development excerpt is not an untouched benchmark.",
            },
            indent=2,
        )
    )
    (a.output / "README.txt").write_text(
        "These are UNREVIEWED model proposals. No training has been run. Correct labels before constructing train/valid/test COCO folders. Keep game/possession groups disjoint. Never mark current development examples as an independent held-out benchmark. training_runner.py validates reviewer approvals and split hashes before training.\n"
    )
    print("Unreviewed images exported:", len(images))


if __name__ == "__main__":
    main()
