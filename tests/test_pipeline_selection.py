"""Exercise selection and dispatch without requiring CUDA or model weights."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pipeline_algorithms import Algorithm, selection
from pipeline_repair import refinement_command
from reconstruction_ui.serve import make_plan, refinement_options, ValidationError


class PipelineSelectionTests(unittest.TestCase):
    def test_catalog_selection(self):
        with patch.object(Algorithm, "missing", return_value=[]):
            self.assertEqual(selection("colmap", "3dgs", "difix3d"),
                             {"preprocessing": "colmap", "reconstruction": "3dgs", "repair": "difix3d"})
            with self.assertRaises(ValueError):
                selection("unknown", "fastgs", "none")

    def test_dispatch_normal_and_legacy(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(Algorithm, "missing", return_value=[]):
            root = Path(temporary)
            frames = root / "images"
            frames.mkdir()
            timestamps = root / "timestamps.csv"
            timestamps.touch()
            values = {"mode": "images", "images": str(frames), "timestamps": str(timestamps),
                      "iterations": 10, "holdout": 5, "longEdge": 518}
            for chosen in ({}, {"preprocessing": "colmap", "reconstruction": "3dgs", "repair": "difix3d"}):
                plan, output = make_plan({**values, **chosen}, root / "run")
                self.assertEqual(output.name, "result")
                command = plan[0][1]
                self.assertEqual(command[command.index("--preprocessing") + 1], chosen.get("preprocessing", "vggt"))
                self.assertEqual(command[command.index("--reconstruction") + 1], chosen.get("reconstruction", "fastgs"))

    def test_refinement_numeric_options_and_cli(self):
        with patch.object(Algorithm, "missing", return_value=[]):
            options = refinement_options({"steps": "3", "views": "2", "mode": "selected"})
            self.assertEqual(options, {"steps": 3, "views": 2, "mode": "selected"})
            command = refinement_command(Path("result"), Path("output"), Path("model.ply"), **options)
            self.assertEqual(command[command.index("--steps") + 1], "3")
            self.assertEqual(command[command.index("--views") + 1], "2")
            with self.assertRaises(ValidationError):
                refinement_options({"steps": "2", "views": "2"})


if __name__ == "__main__":
    unittest.main()
