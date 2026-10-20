import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from classifier import Features, classify, route
from classifier import FFMPEG
from evaluate import summarize
from semantic import PROMPTS, SemanticModel


class ClassifierTests(unittest.TestCase):
    def test_routes(self):
        base = (20., 0., 0., 0., .1, 12, .2)
        self.assertEqual(route(Features(*base))[0], "stable")
        self.assertEqual(route(Features(20., .03, .12, 0., .1, 12, .2))[0], "edited")
        self.assertEqual(route(Features(20., .12, .13, .5, .1, 12, .2))[0], "active")
        self.assertEqual(route(Features(20., .05, .05, .2, .1, 12, .2))[0], "mixed")

    def test_real_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "synthetic.mp4"
            subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i",
                            "color=c=blue:s=128x72:r=2:d=5", "-c:v", "mpeg4", str(video)], check=True)
            model = SemanticModel(Path(__file__).resolve().parents[1] / "data/model")
            result = classify(video, model)
            self.assertIn(result["class"], PROMPTS)
            self.assertEqual(result["visual_class"], "stable")
            self.assertAlmostEqual(sum(result["semantic_scores"].values()), 1., places=4)
            self.assertGreater(result["features"]["samples"], 0)

    def test_evaluation_does_not_invent_ground_truth(self):
        rows = [{"video_id": "x", "class": "sports", "features": {"decode_s": 1., "duration_s": 5.}}]
        self.assertNotIn("accuracy", summarize(rows))
        self.assertEqual(summarize(rows, [{"video_id": "x", "class": "sports"}])["accuracy"], 1.)


if __name__ == "__main__":
    unittest.main()
