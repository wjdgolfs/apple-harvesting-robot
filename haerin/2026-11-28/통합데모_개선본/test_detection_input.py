import json
import unittest
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory

import demo
from detection_input import decode_rle, encode_rle, load_detections


class DetectorInputTests(unittest.TestCase):
    name = "orchard.png"
    size = (180, 120)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.apple = {"id": "a", "score": 0.9, "polygon": [[25, 20], [34, 22], [28, 34]]}

    def load(self, instances, image=None):
        path = self.directory / "orchard.json"
        path.write_text(json.dumps({"image": image or self.name, "instances": instances}), encoding="utf-8")
        return load_detections(self.directory, self.name, self.size)

    def test_valid_old_json(self):
        for score in (0.9, None):
            apple = dict(self.apple, score=score)
            self.assertEqual(self.load([apple]), [apple])

    def test_empty_frame_skips_every_scorer(self):
        empty = self.load([])
        for kind in ("color", "linear", "finetuned"):
            with self.subTest(kind=kind):
                scorer = demo.Ripeness.__new__(demo.Ripeness)
                scorer.kind = kind
                self.assertEqual(scorer.region_scores(empty), [])

    def test_swapped_image(self):
        with self.assertRaisesRegex(ValueError, "image must match"):
            self.load([self.apple], "other.png")

    def test_duplicate_ids(self):
        with self.assertRaisesRegex(ValueError, "duplicates"):
            self.load([dict(self.apple, id=1), dict(self.apple, id="1")])

    def test_invalid_outlines(self):
        for polygon in ([], [[0, 0], [1, 1], [2, 2]], [[1, 1], [180, 1], [2, 2]],
                        [[1, 1], [2, 2], [1, 120]], [[1, 1], [3, 2], [float("nan"), 5]]):
            with self.subTest(polygon=polygon), self.assertRaisesRegex(ValueError, "polygon"):
                self.load([dict(self.apple, polygon=polygon)])

    def test_invalid_score(self):
        for score in (1.1, True, float("nan")):
            with self.subTest(score=score), self.assertRaisesRegex(ValueError, "score"):
                self.load([dict(self.apple, score=score)])

    def test_two_components_and_hole_survive_handoff(self):
        mask = np.zeros((120, 180), dtype=bool)
        mask[20:60, 15:40] = True
        mask[24:30, 19:25] = False
        mask[90:104, 140:156] = True
        encoded = encode_rle(mask)
        instance, = self.load([{"id": "a", "segmentation": encoded}])
        patch, (left, top) = demo.rasterize_geometry(instance["segmentation"], mask.shape)
        restored = np.zeros_like(mask)
        restored[top:top+patch.shape[0], left:left+patch.shape[1]] = patch
        np.testing.assert_array_equal(restored, mask)

    def test_rle_column_order_and_initial_foreground(self):
        mask = np.array([[1, 0, 0], [1, 0, 1]], dtype=bool)
        self.assertEqual(encode_rle(mask), {"size": [2, 3], "counts": [0, 2, 3, 1]})
        np.testing.assert_array_equal(decode_rle(encode_rle(mask), mask.shape), mask)

    def test_invalid_rle_is_rejected(self):
        for seg in ({"size": [180, 120], "counts": [1, 21599]},
                    {"size": [120, 180], "counts": [1, 7]},
                    {"size": [120, 180], "counts": [21600]},
                    {"size": [120, 180], "counts": [-1, 21601]}):
            with self.subTest(seg=seg), self.assertRaisesRegex(ValueError, "segmentation"):
                self.load([{"id": "a", "segmentation": seg}])


if __name__ == "__main__":
    unittest.main()
