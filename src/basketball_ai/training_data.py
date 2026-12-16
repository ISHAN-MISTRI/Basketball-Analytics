"""Strict approval and split checks before supervised model training."""

import hashlib, json
from pathlib import Path
from PIL import Image
from .model import CLASSES


def validate_training_dataset(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "reviewed_manifest.json").read_text())
    approved = {(r["split"], r["file_name"]): r for r in manifest["images"]}
    groups = {}
    image_splits = {}
    summary = {}
    for split, minimum in [("train", 20), ("valid", 5), ("test", 5)]:
        coco = json.loads((root / split / "_annotations.coco.json").read_text())
        if hashlib.sha256(
            (root / split / "_annotations.coco.json").read_bytes()
        ).hexdigest() != manifest.get("annotation_sha256", {}).get(split):
            raise ValueError("Reviewed annotation hash missing or changed")
        if {r["id"]: r["name"] for r in coco["categories"]} != CLASSES:
            raise ValueError("Checkpoint class mapping differs")
        if len(coco["images"]) < minimum:
            raise ValueError("Insufficient reviewed images in " + split)
        ids = {r["id"]: r for r in coco["images"]}
        for image in ids.values():
            record = approved.get((split, image["file_name"]))
            if (
                not record
                or record.get("reviewed") is not True
                or not record.get("reviewer")
                or not record.get("group_id")
            ):
                raise ValueError("Human-reviewed label approval missing")
            path = (root / split / image["file_name"]).resolve()
            if (
                not path.is_relative_to(root)
                or hashlib.sha256(path.read_bytes()).hexdigest()
                != record["image_sha256"]
            ):
                raise ValueError("Image path/hash mismatch")
            with Image.open(path) as im:
                if im.size != (image["width"], image["height"]):
                    raise ValueError("Image dimensions differ from labels")
                im.verify()
            digest = record["image_sha256"]
            if digest in image_splits and image_splits[digest] != split:
                raise ValueError("Same image leaked across splits")
            image_splits[digest] = split
            group = record["group_id"]
            if group in groups and groups[group] != split:
                raise ValueError("Possession/game leakage across splits")
            groups[group] = split
        for a in coco["annotations"]:
            if a["image_id"] not in ids or a["category_id"] not in CLASSES:
                raise ValueError("Invalid annotation references")
            x, y, w, h = a["bbox"]
            im = ids[a["image_id"]]
            if (
                min(x, y) < 0
                or min(w, h) <= 0
                or x + w > im["width"] + 0.1
                or y + h > im["height"] + 0.1
            ):
                raise ValueError("Invalid box geometry")
        summary[split] = {"images": len(ids), "annotations": len(coco["annotations"])}
        if split == "train" and {a["category_id"] for a in coco["annotations"]} != set(
            CLASSES
        ):
            raise ValueError("Training examples missing for checkpoint classes")
    return summary
