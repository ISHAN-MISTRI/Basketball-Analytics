import hashlib, json, tempfile, unittest
from pathlib import Path
from PIL import Image
from basketball_ai.model import CLASSES
from basketball_ai.training_data import validate_training_dataset


class TrainingGateTests(unittest.TestCase):
    def dataset(self, root):
        m = {"images": [], "annotation_sha256": {}}
        for si, (split, n) in enumerate([("train", 20), ("valid", 5), ("test", 5)]):
            folder = root / split
            folder.mkdir()
            images = []
            ann = []
            for i in range(n):
                f = folder / f"{i}.png"
                Image.new("RGB", (16, 16), (i, si * 50, 0)).save(f)
                images.append(dict(id=i, file_name=f.name, width=16, height=16))
                ann.append(
                    dict(id=i, image_id=i, category_id=i % 10, bbox=[1, 1, 3, 3])
                )
                m["images"].append(
                    dict(
                        split=split,
                        file_name=f.name,
                        image_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                        reviewed=True,
                        reviewer="test fixture",
                        group_id=split,
                    )
                )
            label = folder / "_annotations.coco.json"
            label.write_text(
                json.dumps(
                    {
                        "images": images,
                        "annotations": ann,
                        "categories": [dict(id=i, name=n) for i, n in CLASSES.items()],
                    }
                )
            )
            m["annotation_sha256"][split] = hashlib.sha256(
                label.read_bytes()
            ).hexdigest()
        (root / "reviewed_manifest.json").write_text(json.dumps(m))
        return m

    def test_reviewed_disjoint_dataset_preflight(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            self.dataset(p)
            self.assertEqual(validate_training_dataset(p)["train"]["images"], 20)

    def test_unreviewed_or_leaking_groups_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            m = self.dataset(p)
            m["images"][0]["reviewed"] = False
            (p / "reviewed_manifest.json").write_text(json.dumps(m))
            with self.assertRaises(ValueError):
                validate_training_dataset(p)
            m["images"][0]["reviewed"] = True
            for row in m["images"]:
                row["group_id"] = "same-possession"
            (p / "reviewed_manifest.json").write_text(json.dumps(m))
            with self.assertRaises(ValueError):
                validate_training_dataset(p)
